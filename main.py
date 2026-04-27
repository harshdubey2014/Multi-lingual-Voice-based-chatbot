"""
Multilingual voice chatbot: mic → AssemblyAI (REST upload + transcribe) → Gemini → gTTS.

Uses AssemblyAI v2 REST (same pattern as zoom-style batch upload), not realtime WebSocket.
"""

import argparse
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
from dotenv import load_dotenv
from gtts import gTTS
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_google_genai import ChatGoogleGenerativeAI
from pygame import mixer

ASSEMBLYAI_V2 = "https://api.assemblyai.com/v2"
MIN_AUDIO_SIZE_BYTES = 32 * 1024  # skip near-empty segments

LANGUAGE_NAMES = {
    "de": "German",
    "hi": "Hindi",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh": "Chinese",
    "ar": "Arabic",
    "en": "English",
}


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"Missing environment variable: {name}", file=sys.stderr)
        print("Set it in .env (see .env.example).", file=sys.stderr)
        sys.exit(1)
    return value


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 [-1,1] to 16-bit WAV."""
    samples = np.clip(samples.astype(np.float64), -1.0, 1.0)
    data_int16 = (samples * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data_int16.tobytes())


def record_wav(duration_sec: float, sample_rate: int, out_path: Path) -> None:
    n = int(duration_sec * sample_rate)
    audio = sd.rec(n, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    write_wav(out_path, audio.ravel(), sample_rate)


def upload_audio_file(file_path: Path, api_key: str) -> str:
    headers = {"authorization": api_key}
    with open(file_path, "rb") as f:
        response = requests.post(
            f"{ASSEMBLYAI_V2}/upload",
            headers=headers,
            data=f,
            timeout=300,
        )
    if response.status_code == 200:
        return response.json()["upload_url"]
    raise RuntimeError(f"Upload failed: {response.status_code} - {response.text}")


def transcribe_audio(audio_url: str, api_key: str, language_code: str = "en") -> dict:
    headers = {
        "authorization": api_key,
        "content-type": "application/json",
    }
    data = {
        "audio_url": audio_url,
        "speech_models": ["universal"],
        "language_code": language_code,
        "language_detection": language_code == "auto",
        "punctuate": True,
        "format_text": True,
    }
    response = requests.post(
        f"{ASSEMBLYAI_V2}/transcript",
        json=data,
        headers=headers,
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Transcription request failed: {response.status_code} - {response.text}"
        )
    body = response.json()
    if "id" not in body:
        raise RuntimeError(f"Invalid response from AssemblyAI: {body}")
    transcript_id = body["id"]
    polling = f"{ASSEMBLYAI_V2}/transcript/{transcript_id}"
    while True:
        result = requests.get(
            polling, headers={"authorization": api_key}, timeout=60
        ).json()
        status = result.get("status")
        if status == "completed":
            return result
        if status == "error":
            raise RuntimeError(
                f"Transcription failed: {result.get('error', 'unknown error')}"
            )
        time.sleep(2)


class VoiceChatbot:
    def __init__(
        self,
        target_language: str = "en",
        *,
        assemblyai_key: str,
        input_language: str = "en",
        chunk_sec: float = 8.0,
        sample_rate: int = 16_000,
        gemini_model: str = "gemini-2.5-flash",
    ):
        self.target_language = target_language
        self.lang_label = LANGUAGE_NAMES.get(target_language, target_language)
        self.assemblyai_key = assemblyai_key
        self.input_language = input_language
        self.chunk_sec = chunk_sec
        self.sample_rate = sample_rate

        self.llm = ChatGoogleGenerativeAI(model=gemini_model)
        self.memory = ConversationBufferMemory()
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            verbose=False,
        )

        mixer.init()

    def _get_llm_response(self, text: str) -> str:
        prompt = f"""
        User said: "{text}"
        Task:
        1. Respond naturally as a helpful voice assistant.
        2. Keep the response concise and conversational.
        3. Provide ONLY the final response text. Do not add labels.
        """
        reply = self.conversation.predict(input=prompt).strip()
        return self._ensure_target_language(reply)

    def _ensure_target_language(self, text: str) -> str:
        """Force final bot text into the selected output language."""
        if not text:
            return text
        if self.target_language == "en":
            return text

        translate_prompt = f"""
        Translate the text below into {self.lang_label} (ISO 639-1 code: {self.target_language}).
        Return ONLY translated text in {self.lang_label}.
        Text: {text}
        """
        translated = self.conversation.predict(input=translate_prompt).strip()
        return translated or text

    def _speak(self, text: str) -> None:
        try:
            print(f"Bot ({self.lang_label}): {text}")
            tts = gTTS(text=text, lang=self.target_language)
            filename = "response.mp3"
            tts.save(filename)
            mixer.music.load(filename)
            mixer.music.play()
            while mixer.music.get_busy():
                time.sleep(0.1)
            mixer.music.unload()
            os.remove(filename)
        except Exception as e:
            print(f"Error in TTS/Playback: {e}")

    def transcribe_file(self, wav_path: Path) -> str:
        if wav_path.stat().st_size < MIN_AUDIO_SIZE_BYTES:
            return ""
        url = upload_audio_file(wav_path, self.assemblyai_key)
        result = transcribe_audio(url, self.assemblyai_key, self.input_language)
        return (result.get("text") or "").strip()

    def run_loop(self) -> None:
        print(
            f"--- Multilingual voice bot (output: {self.lang_label}, {self.target_language}) ---"
        )
        print(
            f"REST transcription (~{self.chunk_sec:.0f}s per turn). Speak in {self.input_language}. Ctrl+C to exit.\n"
        )

        with tempfile.TemporaryDirectory(prefix="voicebot_") as tmp:
            tmp_path = Path(tmp)
            turn = 0
            while True:
                turn += 1
                wav_file = tmp_path / f"turn_{turn}.wav"
                print(f"[Turn {turn}] Recording {self.chunk_sec:.0f}s — speak now...")
                record_wav(self.chunk_sec, self.sample_rate, wav_file)

                try:
                    text = self.transcribe_file(wav_file)
                except Exception as e:
                    print(f"Transcription error: {e}")
                    continue

                if not text:
                    print("(No speech detected — try again.)\n")
                    continue

                print(f"You: {text}")
                reply = self._get_llm_response(text)
                self._speak(reply)
                print()


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Voice-to-voice chatbot: mic speech → AssemblyAI REST → Gemini → gTTS.",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="Output voice language (ISO 639-1), e.g. en, de, hi, fr",
    )
    parser.add_argument(
        "--input-lang",
        default="en",
        help="Input speech language for transcription (ISO 639-1) or auto",
    )
    parser.add_argument(
        "--chunk",
        type=float,
        default=8.0,
        help="Seconds of audio per turn (default: 8)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16_000,
        help="Recording sample rate (default: 16000)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        help="Gemini model id (default: gemini-2.5-flash; override with GEMINI_MODEL in .env)",
    )
    args = parser.parse_args()

    aai_key = _require_env("ASSEMBLYAI_API_KEY")
    os.environ["GOOGLE_API_KEY"] = _require_env("GOOGLE_API_KEY")

    bot = VoiceChatbot(
        target_language=args.lang.lower(),
        assemblyai_key=aai_key,
        input_language=args.input_lang.lower(),
        chunk_sec=args.chunk,
        sample_rate=args.sample_rate,
        gemini_model=args.model,
    )
    try:
        bot.run_loop()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

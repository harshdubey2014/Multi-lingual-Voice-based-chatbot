# 🎤 Multilingual Voice Chatbot

A voice-to-voice AI chatbot that: - 🎙️ Takes microphone input - 🧠 Uses
AssemblyAI for speech-to-text - 🤖 Uses Gemini (Google AI) for
response - 🔊 Converts response to speech using gTTS

------------------------------------------------------------------------

## 🚀 Features

-   Multilingual input & output
-   Real-time voice interaction
-   Conversation memory (LangChain)
-   Automatic translation support

------------------------------------------------------------------------

## 🛠️ Tech Stack

-   Python
-   AssemblyAI (Speech-to-Text)
-   Google Gemini (LLM)
-   gTTS (Text-to-Speech)
-   LangChain

------------------------------------------------------------------------

## ⚙️ Setup

### 1. Clone repo

git clone https://github.com/your-username/multilingual-voice-bot.git cd
multilingual-voice-bot

### 2. Create virtual environment

python -m venv .venv

Activate (Windows): .venv`\Scripts`{=tex}`\activate`{=tex}

### 3. Install dependencies

pip install -r requirements.txt

### 4. Setup environment variables

Create `.env` file:

ASSEMBLYAI_API_KEY=your_key GOOGLE_API_KEY=your_key

------------------------------------------------------------------------

## ▶️ Run

python main.py --lang en --input-lang en

Example: python main.py --lang hi --input-lang en

------------------------------------------------------------------------

## 📌 Notes

-   Requires microphone access
-   Internet required for APIs
-   Avoid committing `.env`

------------------------------------------------------------------------

## 💡 Future Improvements

-   Real-time streaming (WebSocket)
-   UI (Streamlit / React)
-   Speaker diarization
-   Noise filtering

------------------------------------------------------------------------

## 👨‍💻 Author

Harsh Dubey

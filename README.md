# Real-Time Mic Summarizer (FastAPI Version)

A web application that provides real-time audio transcription and summarization using Groq's Whisper and Llama models.

## Features

- Real-time microphone audio capture and transcription
- Audio preprocessing for optimal Whisper performance
- Live transcript display
- Automatic summarization of recorded speech
- Modern web interface with waveform visualization

## Setup

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your Groq API key:
   ```
   GROQ_API_KEY=your_api_key_here
   ```
4. Run the application:
   ```bash
   uvicorn app:app --reload
   ```
5. Open http://localhost:8000 in your browser

## Requirements

- Python 3.8+
- Microphone access in browser
- Groq API key

## How to Use

1. Click the microphone button to start recording
2. Speak into your microphone
3. Watch the live transcript appear
4. Click stop to generate a summary
5. The summary will appear in the panel below

## Audio Processing

The app preprocesses audio using pydub to:
- Normalize volume levels
- Apply bandpass filtering (300Hz-3400Hz)
- Remove silence gaps
- Convert to 16kHz mono FLAC for optimal Whisper accuracy

## API Endpoints

- `GET /` - Main web interface
- `GET /api/health` - Health check
- `POST /api/transcribe` - Transcribe audio file
- `POST /api/summarize` - Summarize transcript text
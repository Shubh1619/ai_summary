"""
FastAPI web server for Real-Time Mic Summarizer.
Run:  uvicorn app:app --reload
Then open http://localhost:8000
"""

import os
import logging
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

for lib in ("httpx", "httpcore", "groq"):
    logging.getLogger(lib).setLevel(logging.ERROR)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
client = Groq(api_key=GROQ_API_KEY)


class SummarizeRequest(BaseModel):
    transcript: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    return {"status": "ok", "api_key_set": bool(GROQ_API_KEY)}


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), prompt: str = Form("")):
    if not audio:
        raise HTTPException(status_code=400, detail="No audio provided")

    import shutil
    import tempfile

    content_type = audio.content_type or "audio/webm"
    ext = content_type.split("/")[-1].split(";")[0]
    if ext not in ("webm", "mp4", "ogg", "wav", "mp3"):
        ext = "webm"

    fd, temp_path = tempfile.mkstemp(suffix=f".{ext}")
    
    try:
        # Stream file heavily optimizing for zero-memory footprint (<200MB memory limit).
        # Bypass PyDub processing since it brings the entire audio uncompressed into memory.
        with os.fdopen(fd, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)

        if os.path.getsize(temp_path) < 500:
            return {"transcript": "", "skipped": True}

        prompt_text = prompt.strip()
        
        # Universal context mapping for multi-lingual robust transcription
        base_prompt = "Accurately transcribe the speech in its detected original language. Accurately identify names, places, and technical terms. Ignore background noise. "
        full_prompt = base_prompt + prompt_text

        with open(temp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                file=f,
                model="whisper-large-v3",
                prompt=full_prompt,
                response_format="json"
                # Removed language parameter to enable automatic language detection
            )
        
        transcript = transcription.text.strip()
        return {"transcript": transcript}
    except Exception as e:
        print(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail="Transcription failed")
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass


@app.post("/api/summarize")
async def summarize(request: SummarizeRequest):
    transcript = request.transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="No transcript provided")
    
    try:
        summary_prompt = (
            "You are a highly capable multilingual assistant. "
            "Please summarize the following transcript in clear bullet points, highlighting key points, important names, and details. "
            "CRITICAL: Always output your summary in the EXACT same language that the transcript is written in.\n\n"
            f"Transcript:\n{transcript}"
        )
        
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": summary_prompt,
                }
            ],
            model="llama-3.3-70b-versatile", # 70B is significantly more reliable for cross-lingual reasoning
        )
        
        summary = chat_completion.choices[0].message.content.strip()
        return {"summary": summary}
    except Exception as e:
        print(f"Summarization error: {e}")
        raise HTTPException(status_code=500, detail="Summarization failed")
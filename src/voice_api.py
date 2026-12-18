"""FastAPI endpoint for multilingual audio transcription."""
import socket
import threading
import time

from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .voice import WHISPER_SIZE, get_whisper_model, inspect_local_models, transcribe_audio

app = FastAPI(title="ARZIFLOW Voice Transcription API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "whisper_model": WHISPER_SIZE,
        "compute_type": "int8",
        "local_models": inspect_local_models(),
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...), language: Optional[str] = Form(None)):
    data = await file.read()
    result = await run_in_threadpool(transcribe_audio, data, file.filename or "recording.webm", language)
    status_code = 200 if result["success"] else 400
    return JSONResponse(content=result, status_code=status_code)


class ClassifyRequest(BaseModel):
    text: str
    ward: Optional[str] = None
    detected_language: Optional[str] = None
    clarification_response: Optional[str] = None


@app.post("/api/classify")
async def classify_endpoint(req: ClassifyRequest):
    from .context_classifier import classify_petition  # imported here: torch is slow to load
    result = await run_in_threadpool(
        classify_petition,
        req.text,
        req.ward,
        req.detected_language,
        req.clarification_response,
    )
    return JSONResponse(content=result, status_code=200)


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def _warm_up():
    """Load the language models in the background so the first petition and the first recording are not slow."""
    try:
        from .context_classifier import classify_petition
        classify_petition("warm up petition about the street light")
    except Exception:
        pass
    try:
        get_whisper_model()
    except Exception:
        pass


def start_background_server(host: str = "127.0.0.1", port: int = 8000) -> str:
    """Start uvicorn in a daemon thread if not already listening on host:port."""
    url = f"http://{host}:{port}"
    if _port_open(host, port):
        return url

    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="voice-api-server")
    thread.start()
    threading.Thread(target=_warm_up, daemon=True, name="warm-up").start()

    for _ in range(30):
        if _port_open(host, port):
            break
        time.sleep(0.1)
    return url

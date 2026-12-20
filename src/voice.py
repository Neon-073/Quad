"""Local multilingual speech-to-text using faster-whisper (CPU INT8) and local model inspection."""
import os
import tempfile
import threading
import time
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PETITION_MODELS_DIR = ROOT / "PetitionModels"

ALLOWED_EXTENSIONS = {".webm", ".wav", ".mp3", ".ogg", ".m4a", ".flac", ".mp4"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB

LANGUAGE_NAMES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
}

_whisper_lock = threading.Lock()
_whisper_model = None


def get_whisper_model():
    """Load and cache the faster-whisper base multilingual model on CPU (INT8)."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def inspect_local_models():
    """Check which local models in PetitionModels/ are present on disk."""
    checks = {
        "indic-bert": ("config.json", "pytorch_model.bin"),
        "multilingual-e5-small": ("config.json", "model.safetensors"),
        "indictrans2": ("config.json", "model.safetensors"),
    }
    status = {}
    for name, files in checks.items():
        folder = PETITION_MODELS_DIR / name
        available = folder.is_dir() and all((folder / f).is_file() for f in files)
        status[name] = {"path": str(folder), "available": available}
    return status


def _decode_audio_to_16k_mono(path: str) -> np.ndarray:
    """Decode any audio container (.webm, .ogg, .wav, .mp3, .m4a) to 16kHz mono float32."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("No audio stream found in file.")
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def transcribe_audio(file_bytes: bytes, filename: str = "recording.webm") -> dict:
    """Transcribe audio bytes with faster-whisper (multilingual, preserves original language)."""
    t0 = time.perf_counter()
    if not file_bytes:
        return {
            "success": False,
            "transcription": "",
            "detected_language": None,
            "language_name": None,
            "language_probability": 0.0,
            "processing_time": 0.0,
            "error": "Audio recording is empty.",
        }

    if len(file_bytes) > MAX_AUDIO_BYTES:
        return {
            "success": False,
            "transcription": "",
            "detected_language": None,
            "language_name": None,
            "language_probability": 0.0,
            "processing_time": 0.0,
            "error": f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.",
        }

    ext = Path(filename or "recording.webm").suffix.lower() or ".webm"
    if ext not in ALLOWED_EXTENSIONS:
        return {
            "success": False,
            "transcription": "",
            "detected_language": None,
            "language_name": None,
            "language_probability": 0.0,
            "processing_time": 0.0,
            "error": f"Unsupported audio format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        }

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        audio = _decode_audio_to_16k_mono(tmp_path)
        if audio.size == 0:
            return {
                "success": False,
                "transcription": "",
                "detected_language": None,
                "language_name": None,
                "language_probability": 0.0,
                "processing_time": round(time.perf_counter() - t0, 3),
                "error": "Audio recording is empty.",
            }

        model = get_whisper_model()
        segments, info = model.transcribe(
            audio,
            task="transcribe",  # preserve original spoken language
            beam_size=5,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed = round(time.perf_counter() - t0, 3)

        if not text:
            return {
                "success": False,
                "transcription": "",
                "detected_language": getattr(info, "language", None),
                "language_name": LANGUAGE_NAMES.get(getattr(info, "language", ""), getattr(info, "language", None)),
                "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
                "processing_time": elapsed,
                "error": "No speech detected in the audio. Please try speaking clearly.",
            }

        lang = info.language
        return {
            "success": True,
            "transcription": text,
            "detected_language": lang,
            "language_name": LANGUAGE_NAMES.get(lang, lang),
            "language_probability": round(float(info.language_probability), 4),
            "processing_time": elapsed,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "transcription": "",
            "detected_language": None,
            "language_name": None,
            "language_probability": 0.0,
            "processing_time": round(time.perf_counter() - t0, 3),
            "error": f"Transcription failed: {exc}",
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

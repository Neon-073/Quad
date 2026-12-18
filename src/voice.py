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


WHISPER_SIZE = os.getenv("WHISPER_MODEL", "small")  # "base" is too weak for Tamil, Hindi and Telugu; "small" is the CPU sweet spot
SUPPORTED = ("en", "ta", "hi", "te")  # the petition languages; detection is restricted to these
# A short domain hint in each language helps Whisper spell civic words (street light, drain, ward) correctly.
PROMPTS = {
    "en": "A citizen petition about water supply, roads, electricity, street lights, garbage, drains, health or police.",
    "ta": "குடிநீர், சாலை, மின்சாரம், தெருவிளக்கு, குப்பை, சாக்கடை, சுகாதாரம், காவல்துறை தொடர்பான குடிமக்கள் மனு.",
    "hi": "पानी, सड़क, बिजली, स्ट्रीट लाइट, कचरा, नाली, स्वास्थ्य या पुलिस के बारे में नागरिक की शिकायत।",
    "te": "నీరు, రోడ్డు, విద్యుత్, వీధి దీపం, చెత్త, డ్రైనేజీ, ఆరోగ్యం లేదా పోలీసు గురించి పౌర ఫిర్యాదు.",
}
MIN_SECONDS = 0.6


def get_whisper_model():
    """Load and cache faster-whisper on CPU (INT8). Uses PetitionModels/whisper-<size> when it exists, else downloads."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                local = PETITION_MODELS_DIR / f"whisper-{WHISPER_SIZE}"
                # Use the local copy when it is complete. Otherwise fall back to "base" so a missing file never blocks the demo.
                source = str(local) if (local / "model.bin").is_file() else ("base" if WHISPER_SIZE == "small" else WHISPER_SIZE)
                _whisper_model = WhisperModel(source, device="cpu", compute_type="int8", cpu_threads=max(2, (os.cpu_count() or 4) // 2))
    return _whisper_model


def _prepare(audio: np.ndarray) -> np.ndarray:
    """Browser microphones are often quiet. Remove DC offset, then scale so the loudest part sits near 0.9."""
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if 1e-4 < peak < 0.6:
        audio = audio * (0.9 / peak)
    return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)


def _pick_language(model, audio, forced=None):
    """Return (language, probability, was_forced). Auto-detection only chooses among our supported languages, because
    short clips of Tamil are otherwise often labelled Malayalam or Kannada, and the wrong language ruins the text."""
    if forced in SUPPORTED:
        return forced, 1.0, True
    _, _, all_probs = model.detect_language(audio, language_detection_segments=2)
    probs = {l: p for l, p in all_probs if l in SUPPORTED}
    total = sum(probs.values()) or 1.0
    best = max(probs, key=probs.get)
    return best, probs[best] / total, False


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


def transcribe_audio(file_bytes: bytes, filename: str = "recording.webm", language: str = None) -> dict:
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

        if audio.size < MIN_SECONDS * 16000:
            return {
                "success": False, "transcription": "", "detected_language": None, "language_name": None,
                "language_probability": 0.0, "processing_time": round(time.perf_counter() - t0, 3),
                "error": "The recording is too short. Please speak for at least a second.",
            }
        audio = _prepare(audio)
        model = get_whisper_model()
        lang, lang_prob, forced = _pick_language(model, audio, (language or "").lower() or None)
        segments, info = model.transcribe(
            audio,
            task="transcribe",  # keep the language that was spoken
            language=lang,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(threshold=0.35, min_silence_duration_ms=700, speech_pad_ms=400),
            condition_on_previous_text=False,  # stops one bad phrase from repeating through the whole text
            initial_prompt=PROMPTS[lang],
            temperature=[0.0, 0.2, 0.4],
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.6,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        if text.strip(" .।") == PROMPTS[lang].strip(" .।"):
            text = ""  # Whisper sometimes echoes its hint when there is no speech
        elapsed = round(time.perf_counter() - t0, 3)

        if not text:
            return {
                "success": False, "transcription": "", "detected_language": lang,
                "language_name": LANGUAGE_NAMES.get(lang, lang), "language_probability": round(lang_prob, 4),
                "processing_time": elapsed, "error": "No speech detected in the audio. Please try speaking clearly.",
            }

        return {
            "success": True, "transcription": text, "detected_language": lang,
            "language_name": LANGUAGE_NAMES.get(lang, lang), "language_probability": round(lang_prob, 4),
            "language_forced": forced, "processing_time": elapsed, "error": None,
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

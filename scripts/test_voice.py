"""End-to-end speech test: Windows text-to-speech makes a WAV, Whisper transcribes it, the classifier routes it.

    python scripts/test_voice.py
English only (Windows ships no Tamil voice); Tamil and Hindi must be tried with a real microphone.
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.voice import WHISPER_SIZE, transcribe_audio  # noqa: E402

SENTENCES = [
    "There has been no drinking water on Gandhi Street for five days and the children are falling ill.",
    "The street light near the market on Nehru Road is not working.",
    "A live electric wire has fallen on the road near the school.",
]


def speak(text, path):
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{text}'); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main():
    from src.context_classifier import classify_petition
    print("whisper model:", WHISPER_SIZE)
    for i, s in enumerate(SENTENCES):
        wav = Path(tempfile.gettempdir()) / f"arziflow_tts_{i}.wav"
        speak(s, wav)
        t0 = time.perf_counter()
        r = transcribe_audio(wav.read_bytes(), wav.name)
        print(f"\nsaid : {s}\nheard: {r['transcription']}  [{r['language_name']}, {r['processing_time']}s, ok={r['success']}]")
        if r["success"]:
            c = classify_petition(r["transcription"], ward="Ward 5")
            print(f"routed: {c['classification_status']} / {c['predicted_department']} / urgency {c['urgency']}")
        wav.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

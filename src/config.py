"""Central configuration and thresholds for Petition Triage Engine."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
PETITION_MODELS_DIR = ROOT / "PetitionModels"

INDIC_BERT_DIR = PETITION_MODELS_DIR / "indic-bert"
E5_SMALL_DIR = PETITION_MODELS_DIR / "multilingual-e5-small"
INDICTRANS2_DIR = PETITION_MODELS_DIR / "indictrans2"
CONTEXT_MODEL_PATH = MODELS_DIR / "context_classifier.joblib"
CONTEXT_METRICS_PATH = MODELS_DIR / "context_metrics.json"

# Confidence & uncertainty thresholds (configurable via environment variables)
CONFIDENCE_AUTO_ROUTE = float(os.getenv("CONFIDENCE_AUTO_ROUTE", "0.85"))
CONFIDENCE_CONFIRM = float(os.getenv("CONFIDENCE_CONFIRM", "0.60"))
E5_SIMILARITY_MIN = float(os.getenv("E5_SIMILARITY_MIN", "0.72"))

DEPARTMENTS = ["water", "roads", "electricity", "sanitation", "health", "police"]
INTENTS = ["valid_petition", "ambiguous", "incomplete", "unrelated"]
SEED = 42

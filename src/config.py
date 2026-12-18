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
# weight of the E5+IndicBERT classifier when blending departments with the TF-IDF/embedding hybrid (chosen by eval/run_context_eval.py)
ENSEMBLE_CONTEXT_WEIGHT = float(os.getenv("ENSEMBLE_CONTEXT_WEIGHT", "0.25"))
# the intent gate only blocks a petition when it is at least this sure that it is not a clear complaint
INTENT_MIN_CONFIDENCE = float(os.getenv("INTENT_MIN_CONFIDENCE", "0.55"))

DEPARTMENTS = ["water", "roads", "electricity", "sanitation", "health", "police"]
INTENTS = ["valid_petition", "ambiguous", "incomplete", "unrelated"]
SEED = 42

"""Context-aware multilingual petition classification using local E5-small + IndicBERT."""
import logging
import threading
from typing import Optional

import joblib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from .config import (
    CONFIDENCE_AUTO_ROUTE,
    CONFIDENCE_CONFIRM,
    CONTEXT_MODEL_PATH,
    E5_SIMILARITY_MIN,
    E5_SMALL_DIR,
    INDIC_BERT_DIR,
)
from .text_utils import clean_text, short_issue

logger = logging.getLogger("arziflow.context")

CATEGORY_LABELS = {
    "water": "Water Supply & Pipelines",
    "roads": "Roads & Pedestrian Safety",
    "electricity": "Electricity & Streetlights",
    "sanitation": "Sanitation & Waste Management",
    "health": "Public Health & Medical",
    "police": "Law & Order / Police",
}

_lock = threading.Lock()
_encoders = None
_bundle = None


def _get_encoders():
    global _encoders
    if _encoders is None:
        with _lock:
            if _encoders is None:
                e5 = SentenceTransformer(str(E5_SMALL_DIR), local_files_only=True, device="cpu")
                tok = AutoTokenizer.from_pretrained(str(INDIC_BERT_DIR), local_files_only=True, use_fast=False)
                ib = AutoModel.from_pretrained(str(INDIC_BERT_DIR), local_files_only=True)
                ib.eval()
                _encoders = (e5, tok, ib)
    return _encoders


def _get_bundle():
    global _bundle
    if _bundle is None:
        with _lock:
            if _bundle is None:
                if not CONTEXT_MODEL_PATH.exists():
                    raise FileNotFoundError(
                        f"Context classifier not found at {CONTEXT_MODEL_PATH}. Run: python -m src.train_context"
                    )
                _bundle = joblib.load(CONTEXT_MODEL_PATH)
    return _bundle


def _encode_single(text: str):
    e5, tok, ib = _get_encoders()
    e5_vec = e5.encode([f"query: {text}"], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    with torch.no_grad():
        enc = tok([text], padding=True, truncation=True, max_length=128, return_tensors="pt")
        out = ib(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        ib_vec = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)
    return np.hstack([e5_vec, ib_vec]).astype(np.float32), e5_vec[0]


def _retrieve_similar(e5_vec: np.ndarray, top_k: int = 3):
    bundle = _get_bundle()
    pool = bundle["pool"]
    scores = pool["e5_embeddings"] @ e5_vec
    top_idx = np.argsort(-scores)[:top_k]
    results = []
    for i in top_idx:
        sc = float(scores[i])
        if sc >= E5_SIMILARITY_MIN:
            results.append({
                "text": pool["texts"][i],
                "department": pool["departments"][i],
                "score": round(sc, 3),
            })
    return results


def _build_clarification(text: str, status: str, top_depts: list[tuple[str, float]]) -> dict:
    """Generate dynamic, context-relevant clarification questions and options."""
    low = text.lower()
    if status == "unrelated":
        return {
            "question": "This description does not appear to be a civic or government service petition. Could you describe the actual public issue or service request?",
            "options": [
                "Report a civic issue (water, roads, streetlight, garbage, health, or police)",
                "Request a new public facility or repair",
                "Something else (explain below)",
            ],
        }

    if "zebra" in low and "crossing" not in low:
        return {
            "question": "What do you mean by 'zebra'? Please clarify so we route this correctly:",
            "options": [
                "A zebra crossing needs repair or repainting",
                "A new zebra crossing is required",
                "An actual animal is on the road",
                "Something else",
            ],
        }

    if "zebra crossing" in low:
        return {
            "question": "What is the specific issue with the zebra crossing?",
            "options": [
                "The zebra crossing paint has faded or worn out",
                "Please construct a new zebra crossing here",
                "The zebra crossing is damaged or blocked",
                "Something else",
            ],
        }

    if status == "insufficient_info":
        return {
            "question": "Your description is too brief to route to a department. What is the exact problem and where is it located?",
            "options": [
                f"Issue related to {CATEGORY_LABELS.get(top_depts[0][0], top_depts[0][0])}",
                f"Issue related to {CATEGORY_LABELS.get(top_depts[1][0], top_depts[1][0])}",
                "Something else (describe in detail below)",
            ],
        }

    # General ambiguous petition: tailor options to top-2 candidate departments
    d1, d2 = top_depts[0][0], top_depts[1][0]
    return {
        "question": "Please clarify what specific issue or request you are reporting:",
        "options": [
            f"Repair or service complaint ({CATEGORY_LABELS.get(d1, d1)})",
            f"Repair or service complaint ({CATEGORY_LABELS.get(d2, d2)})",
            "Request for a new public facility",
            "Something else (specify below)",
        ],
    }


def classify_petition(
    text: str,
    ward: Optional[str] = None,
    detected_language: Optional[str] = None,
    clarification_response: Optional[str] = None,
) -> dict:
    """Run the full context-aware classification pipeline."""
    from .triage import _clerk_for, _find_ward, detect_language, keyword_predict

    original_text = text or ""
    combined_text = original_text.strip()
    if clarification_response and clarification_response.strip():
        combined_text = f"{combined_text}. Clarification: {clarification_response.strip()}"

    processed_text = clean_text(combined_text)
    lang = detected_language or (detect_language(processed_text) if processed_text else "en")

    if not processed_text or len(processed_text) < 3:
        clar = _build_clarification(processed_text, "insufficient_info", [("water", 0.5), ("roads", 0.5)])
        return {
            "original_text": original_text,
            "processed_text": processed_text,
            "language": lang,
            "classification_status": "insufficient_info",
            "intent": "incomplete",
            "predicted_category": None,
            "predicted_department": None,
            "confidence": 0.0,
            "urgency": "low",
            "urgency_reason": "Insufficient information provided",
            "ward": ward or "",
            "clerk_id": None,
            "issue": "",
            "similar_examples": [],
            "semantic_agreement": False,
            "clarification_question": clar["question"],
            "clarification_options": clar["options"],
            "needs_confirmation": False,
            "model_version": "v4-indicbert+e5-context",
        }

    bundle = _get_bundle()
    feat, e5_vec = _encode_single(processed_text)

    intent_probs = bundle["intent_clf"].predict_proba(feat)[0]
    intent_classes = bundle["intent_classes"]
    intent_idx = int(np.argmax(intent_probs))
    intent = intent_classes[intent_idx]
    intent_conf = float(intent_probs[intent_idx])

    dept_probs = bundle["dept_clf"].predict_proba(feat)[0]
    dept_classes = bundle["dept_classes"]
    ranked_depts = sorted(zip(dept_classes, [float(p) for p in dept_probs]), key=lambda x: -x[1])
    top_dept, dept_conf = ranked_depts[0]

    similar = _retrieve_similar(e5_vec, top_k=3)
    semantic_agree = bool(similar and similar[0]["department"] == top_dept)

    # Effective confidence: calibrated dept probability, boosted slightly by E5 semantic agreement
    effective_conf = dept_conf * (0.96 + 0.04 * (1.0 if semantic_agree else 0.0))
    effective_conf = min(0.99, round(effective_conf, 4))

    found_ward = _find_ward(processed_text, ward)
    clerk_id = _clerk_for(found_ward) if found_ward else None

    if intent == "unrelated":
        clar = _build_clarification(processed_text, "unrelated", ranked_depts)
        return {
            "original_text": original_text,
            "processed_text": processed_text,
            "language": lang,
            "classification_status": "unrelated",
            "intent": intent,
            "predicted_category": None,
            "predicted_department": None,
            "confidence": round(intent_conf, 4),
            "urgency": "low",
            "urgency_reason": "Input does not appear to be a government petition",
            "ward": found_ward or "",
            "clerk_id": None,
            "issue": short_issue(processed_text),
            "similar_examples": similar,
            "semantic_agreement": False,
            "clarification_question": clar["question"],
            "clarification_options": clar["options"],
            "needs_confirmation": False,
            "model_version": bundle["version"],
        }

    if intent in ("ambiguous", "incomplete") or effective_conf < CONFIDENCE_CONFIRM:
        status = "insufficient_info" if intent == "incomplete" else "ambiguous"
        clar = _build_clarification(processed_text, status, ranked_depts)
        return {
            "original_text": original_text,
            "processed_text": processed_text,
            "language": lang,
            "classification_status": status,
            "intent": intent,
            "predicted_category": None,
            "predicted_department": None,
            "confidence": round(effective_conf, 4),
            "urgency": "mid",
            "urgency_reason": "Clarification required before routing",
            "ward": found_ward or "",
            "clerk_id": None,
            "issue": short_issue(processed_text),
            "similar_examples": similar,
            "semantic_agreement": semantic_agree,
            "clarification_question": clar["question"],
            "clarification_options": clar["options"],
            "needs_confirmation": False,
            "model_version": bundle["version"],
        }

    # Valid petition: determine auto-route vs confirmation needed
    needs_confirm = effective_conf < CONFIDENCE_AUTO_ROUTE or (bool(similar) and not semantic_agree)
    status = "confirm_needed" if needs_confirm else "valid"

    kw = keyword_predict(processed_text, dept_hint=top_dept)
    return {
        "original_text": original_text,
        "processed_text": processed_text,
        "language": lang,
        "classification_status": status,
        "intent": intent,
        "predicted_category": CATEGORY_LABELS.get(top_dept, top_dept.capitalize()),
        "predicted_department": top_dept,
        "confidence": round(effective_conf, 4),
        "urgency": kw["urgency"],
        "urgency_reason": kw["reason"],
        "ward": found_ward or "",
        "clerk_id": clerk_id,
        "issue": short_issue(processed_text),
        "similar_examples": similar,
        "semantic_agreement": semantic_agree,
        "clarification_question": None,
        "clarification_options": [],
        "needs_confirmation": needs_confirm,
        "model_version": bundle["version"],
    }

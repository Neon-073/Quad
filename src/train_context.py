"""Train and evaluate the context-aware multilingual classifier using local E5 + IndicBERT.

Run:
    python -m src.train_context
"""
import csv
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from .config import (
    CONTEXT_METRICS_PATH,
    CONTEXT_MODEL_PATH,
    DATA_DIR,
    E5_SMALL_DIR,
    INDIC_BERT_DIR,
    MODELS_DIR,
    SEED,
)

# Contrastive, ambiguous, incomplete, unrelated, and Telugu/Hindi/Tamil/English examples
# to prevent keyword false positives (e.g. "there is a zebra" -> Roads).
CONTRASTIVE_EXAMPLES = [
    # --- AMBIGUOUS (must ask for clarification, never auto-route) ---
    ("there is a zebra", "ambiguous", "none", "en"),
    ("there is a zebra crossing", "ambiguous", "none", "en"),
    ("there is a zebra crossing near my school", "ambiguous", "none", "en"),
    ("zebra crossing near the junction", "ambiguous", "none", "en"),
    ("there is a streetlight near my house", "ambiguous", "none", "en"),
    ("there is a pothole", "ambiguous", "none", "en"),
    ("something is wrong near the school gate", "ambiguous", "none", "en"),
    ("issue near temple road", "ambiguous", "none", "en"),
    ("problem in our street", "ambiguous", "none", "en"),
    ("there is a pipe on gandhi street", "ambiguous", "none", "en"),
    ("dustbin near market area", "ambiguous", "none", "en"),
    ("hospital near bus stand", "ambiguous", "none", "en"),
    ("police station near railway gate", "ambiguous", "none", "en"),
    ("எங்கள் தெருவில் ஒரு பிரச்சனை உள்ளது", "ambiguous", "none", "ta"),
    ("பள்ளி அருகே சாலை", "ambiguous", "none", "ta"),
    ("हमारे इलाके में कुछ समस्या है", "ambiguous", "none", "hi"),
    ("स्कूल के पास सड़क", "ambiguous", "none", "hi"),
    ("మా వీధిలో సమస్య ఉంది", "ambiguous", "none", "te"),
    ("school pakkathula zebra crossing irukku", "ambiguous", "none", "tanglish"),
    ("road la oru vishayam irukku", "ambiguous", "none", "tanglish"),

    # --- INCOMPLETE (insufficient information) ---
    ("help", "incomplete", "none", "en"),
    ("please help", "incomplete", "none", "en"),
    ("urgent", "incomplete", "none", "en"),
    ("water", "incomplete", "none", "en"),
    ("road", "incomplete", "none", "en"),
    ("electricity", "incomplete", "none", "en"),
    ("garbage", "incomplete", "none", "en"),
    ("problem", "incomplete", "none", "en"),
    ("not working", "incomplete", "none", "en"),
    ("please check", "incomplete", "none", "en"),
    ("fix it", "incomplete", "none", "en"),
    ("தண்ணீர்", "incomplete", "none", "ta"),
    ("உதவி", "incomplete", "none", "ta"),
    ("प्रॉब्लम", "incomplete", "none", "hi"),
    ("मदद", "incomplete", "none", "hi"),
    ("సహాయం", "incomplete", "none", "te"),
    ("నీరు", "incomplete", "none", "te"),
    ("thanni", "incomplete", "none", "tanglish"),
    ("udavi pannunga", "incomplete", "none", "tanglish"),

    # --- UNRELATED / NON-CIVIC (must not route to any government department) ---
    ("a zebra is roaming on the road", "unrelated", "none", "en"),
    ("a wild zebra escaped and is walking outside", "unrelated", "none", "en"),
    ("i saw a lion in the zoo yesterday", "unrelated", "none", "en"),
    ("the weather is very pleasant today", "unrelated", "none", "en"),
    ("happy birthday to my friend", "unrelated", "none", "en"),
    ("what is the score of the cricket match", "unrelated", "none", "en"),
    ("hello how are you doing", "unrelated", "none", "en"),
    ("i like eating mangoes in summer", "unrelated", "none", "en"),
    ("this is a test message for nothing", "unrelated", "none", "en"),
    ("my phone battery is low", "unrelated", "none", "en"),
    ("காட்டில் ஒரு வரிக்குதிரை ஓடுகிறது", "unrelated", "none", "ta"),
    ("आज मौसम बहुत अच्छा है", "unrelated", "none", "hi"),
    ("ఈ రోజు వాతావరణం చాలా బాగుంది", "unrelated", "none", "te"),
    ("inniku weather romba nalla irukku", "unrelated", "none", "tanglish"),

    # --- VALID CONTRASTIVE PETITIONS (specific complaints / facility requests) ---
    ("The zebra crossing paint has faded near the school", "valid_petition", "roads", "en"),
    ("Zebra crossing markings are completely worn out on Main Road", "valid_petition", "roads", "en"),
    ("Please construct a zebra crossing near our school", "valid_petition", "roads", "en"),
    ("We request a new zebra crossing in front of the hospital", "valid_petition", "roads", "en"),
    ("Please build a speed breaker and pedestrian crossing near the school", "valid_petition", "roads", "en"),
    ("Kindly install a new zebra crossing on Main Road", "valid_petition", "roads", "en"),
    ("Please install a new streetlight near the temple gate", "valid_petition", "electricity", "en"),
    ("We request a public dustbin at the market junction", "valid_petition", "sanitation", "en"),
    ("The streetlight near my house is not working", "valid_petition", "electricity", "en"),
    ("Garbage has not been collected for three days", "valid_petition", "sanitation", "en"),
    ("There is a pothole on the main road", "valid_petition", "roads", "en"),
    ("Water supply has stopped in our area", "valid_petition", "water", "en"),
    ("Broken water pipeline is leaking on Temple Road", "valid_petition", "water", "en"),
    ("Live electric wire hanging near school gate", "valid_petition", "electricity", "en"),
    ("Overflowing sewage drain causing bad smell on Gandhi Street", "valid_petition", "sanitation", "en"),
    ("Dengue fever cases increasing due to stagnant water mosquitoes", "valid_petition", "health", "en"),
    ("Frequent chain snatching and theft at night near bus stand", "valid_petition", "police", "en"),
    # Telugu valid petitions
    ("మా వీధిలో ఐదు రోజులుగా తాగునీరు రావడం లేదు", "valid_petition", "water", "te"),
    ("ప్రధాన రహదారిపై పెద్ద గుంతలు ఉన్నాయి ప్రమాదాలు జరుగుతున్నాయి", "valid_petition", "roads", "te"),
    ("మా ఇంటి దగ్గర వీధి దీపం వెలగడం లేదు", "valid_petition", "electricity", "te"),
    ("మూడు రోజులుగా చెత్త సేకరించడం లేదు దుర్వాసన వస్తోంది", "valid_petition", "sanitation", "te"),
    ("దోమల బెడద ఎక్కువైంది డెంగ్యూ జ్వరాలు వస్తున్నాయి", "valid_petition", "health", "te"),
    ("రాత్రి సమయంలో దొంగతనాలు జరుగుతున్నాయి పోలీసు గస్తీ పెంచండి", "valid_petition", "police", "te"),
    # Hindi valid petitions
    ("हमारे इलाके में पिछले पांच दिनों से पानी की आपूर्ति बंद है", "valid_petition", "water", "hi"),
    ("मुख्य सड़क पर बड़ा गड्ढा है कृपया मरम्मत कराएं", "valid_petition", "roads", "hi"),
    ("हमारे घर के पास स्ट्रीट लाइट काम नहीं कर रही है", "valid_petition", "electricity", "hi"),
    ("तीन दिनों से कचरा नहीं उठाया गया है", "valid_petition", "sanitation", "hi"),
    # Tamil valid petitions
    ("பள்ளி அருகே ஜீப்ரா கிராசிங் கோடுகள் அழிந்துவிட்டன மீண்டும் வரையவும்", "valid_petition", "roads", "ta"),
    ("எங்கள் தெருவில் குடிநீர் விநியோகம் நின்றுவிட்டது", "valid_petition", "water", "ta"),
    ("எங்கள் வீட்டின் அருகே தெருவிளக்கு எரியவில்லை", "valid_petition", "electricity", "ta"),
    ("மூன்று நாட்களாக குப்பை அள்ளப்படவில்லை", "valid_petition", "sanitation", "ta"),
]


def _load_encoders():
    e5 = SentenceTransformer(str(E5_SMALL_DIR), local_files_only=True, device="cpu")
    tok = AutoTokenizer.from_pretrained(str(INDIC_BERT_DIR), local_files_only=True, use_fast=False)
    ib = AutoModel.from_pretrained(str(INDIC_BERT_DIR), local_files_only=True)
    ib.eval()
    return e5, tok, ib


def _encode_features(texts, e5, tok, ib, batch_size=32):
    """Concatenate normalized E5-small embeddings (384) + mean-pooled IndicBERT embeddings (768)."""
    e5_inputs = [f"passage: {t}" for t in texts]
    e5_vecs = e5.encode(e5_inputs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)

    ib_vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = ib(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            norm = torch.nn.functional.normalize(pooled, p=2, dim=1)
            ib_vecs.append(norm.cpu().numpy())
    ib_mat = np.vstack(ib_vecs)
    return np.hstack([e5_vecs, ib_mat]).astype(np.float32), e5_vecs.astype(np.float32)


def _load_base_train():
    rows = []
    with open(DATA_DIR / "train.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            txt = re.sub(r"\s+", " ", r["text"]).strip()
            if txt:
                rows.append((txt, "valid_petition", r["department"], r.get("language", "en")))
    return rows


def train_and_evaluate():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    base_rows = _load_base_train()
    from .make_intent import build as intent_rows
    all_rows = base_rows + CONTRASTIVE_EXAMPLES + intent_rows()
    texts = [r[0] for r in all_rows]
    intents = [r[1] for r in all_rows]
    depts = [r[2] for r in all_rows]
    langs = [r[3] for r in all_rows]

    idx = np.arange(len(all_rows))
    train_idx, temp_idx = train_test_split(idx, test_size=0.25, stratify=intents, random_state=SEED)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=[intents[i] for i in temp_idx], random_state=SEED
    )

    print(f"Dataset split -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")
    e5, tok, ib = _load_encoders()
    X_all, E5_all = _encode_features(texts, e5, tok, ib)

    # 1. Intent / completeness classifier (valid_petition vs ambiguous vs incomplete vs unrelated)
    base_intent_lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=SEED)
    intent_clf = CalibratedClassifierCV(base_intent_lr, cv=3, method="sigmoid")
    intent_clf.fit(X_all[train_idx], [intents[i] for i in train_idx])

    # 2. Department classifier (only on valid_petition rows in train_idx)
    valid_train_idx = [i for i in train_idx if intents[i] == "valid_petition"]
    base_dept_lr = LogisticRegression(C=6.0, max_iter=2000, class_weight="balanced", random_state=SEED)
    dept_clf = CalibratedClassifierCV(base_dept_lr, cv=3, method="sigmoid")
    dept_clf.fit(X_all[valid_train_idx], [depts[i] for i in valid_train_idx])

    # Evaluate on test_idx
    y_intent_true = [intents[i] for i in test_idx]
    y_intent_pred = intent_clf.predict(X_all[test_idx])
    intent_acc = accuracy_score(y_intent_true, y_intent_pred)
    intent_f1 = f1_score(y_intent_true, y_intent_pred, average="macro")

    valid_test_idx = [i for i in test_idx if intents[i] == "valid_petition"]
    y_dept_true = [depts[i] for i in valid_test_idx]
    y_dept_pred = dept_clf.predict(X_all[valid_test_idx])
    dept_acc = accuracy_score(y_dept_true, y_dept_pred)
    dept_f1 = f1_score(y_dept_true, y_dept_pred, average="macro")

    non_valid_test = [i for i in test_idx if intents[i] != "valid_petition"]
    fp_routed = sum(1 for i in non_valid_test if intent_clf.predict(X_all[i : i + 1])[0] == "valid_petition")
    fp_rate = fp_routed / max(1, len(non_valid_test))

    # Build semantic retrieval index from all valid_petition training rows
    valid_pool_idx = [i for i in range(len(all_rows)) if intents[i] == "valid_petition"]
    pool = {
        "texts": [texts[i] for i in valid_pool_idx],
        "departments": [depts[i] for i in valid_pool_idx],
        "languages": [langs[i] for i in valid_pool_idx],
        "e5_embeddings": E5_all[valid_pool_idx],
    }

    MODELS_DIR.mkdir(exist_ok=True)
    bundle = {
        "intent_clf": intent_clf,
        "dept_clf": dept_clf,
        "pool": pool,
        "intent_classes": list(intent_clf.classes_),
        "dept_classes": list(dept_clf.classes_),
        "version": "v4-indicbert+e5-context",
    }
    joblib.dump(bundle, CONTEXT_MODEL_PATH)

    metrics = {
        "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "intent_accuracy": round(float(intent_acc), 4),
        "intent_macro_f1": round(float(intent_f1), 4),
        "intent_confusion_matrix": confusion_matrix(y_intent_true, y_intent_pred, labels=list(intent_clf.classes_)).tolist(),
        "intent_labels": list(intent_clf.classes_),
        "department_accuracy": round(float(dept_acc), 4),
        "department_macro_f1": round(float(dept_f1), 4),
        "department_confusion_matrix": confusion_matrix(y_dept_true, y_dept_pred, labels=list(dept_clf.classes_)).tolist(),
        "department_labels": list(dept_clf.classes_),
        "false_positive_dept_rate": round(float(fp_rate), 4),
        "intent_report": classification_report(y_intent_true, y_intent_pred, output_dict=True, zero_division=0),
        "department_report": classification_report(y_dept_true, y_dept_pred, output_dict=True, zero_division=0),
    }
    CONTEXT_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Intent Acc: {intent_acc:.3f} | Intent Macro-F1: {intent_f1:.3f}")
    print(f"Dept   Acc: {dept_acc:.3f} | Dept   Macro-F1: {dept_f1:.3f} | FP Dept Rate: {fp_rate:.3f}")
    print(f"Saved model -> {CONTEXT_MODEL_PATH}")
    print(f"Saved metrics -> {CONTEXT_METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()

"""triage(): the one function the rest of the team builds on.

The returned dict shape is the CONTRACT (walkthrough section 2.4). It must not change when models improve.

How it decides (v1):
    department : trained TF-IDF + logistic regression model; its top probability is the confidence.
                 If no trained model exists (models/ missing) it falls back to keyword rules.
    urgency    : keyword RULES first (danger words, 4+ days without an essential service, vulnerable people,
                 requests). Rules give a readable reason. If no rule fires, the trained model decides.
    needs_review: low department confidence, unknown ward, or model and rules disagree on urgency.

    python -m src.triage "No water for five days, children are unwell, Ward 12"
    python -m src.triage "Gandhi Street la 5 naala thanni varala" --ward "Ward 5"
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from .text_utils import clean_text, short_issue

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REVIEW_CONFIDENCE = 0.50  # below this top-class probability the petition goes to a clerk for review

DEPT_KEYWORDS = {
    "water": ["water", "pipe", "tap", "thanni", "kudineer", "தண்ணீர்", "குடிநீர்", "पानी", "पाइपलाइन"],
    "roads": ["pothole", "road", "manhole", "zebra crossing", "pedestrian crossing", "pallam", "சாலை", "பள்ளம்", "सड़क", "गड्ढा", "मैनहोल"],
    "electricity": ["electric", "wire", "power", "street light", "streetlight", "lamp", "pole", "current",
                    "மின்", "தெருவிளக்கு", "बिजली", "तार", "स्ट्रीट लाइट"],
    "sanitation": ["garbage", "waste", "drain", "sewage", "dustbin", "dead animal", "kuppai", "kazhivu",
                   "குப்பை", "சாக்கடை", "கழிவுநீர்", "कचरा", "नाला", "डस्टबिन"],
    "health": ["mosquito", "fever", "clinic", "doctor", "ambulance", "patient", "health", "medical",
               "கொசு", "காய்ச்சல்", "மருத்துவ", "ஆம்புலன்ஸ்", "मच्छर", "बुखार", "डॉक्टर", "एम्बुलेंस", "मरीज"],
    "police": ["theft", "stole", "fight", "weapon", "police", "loud music", "noise", "patrol", "thirudu",
               "திருட்டு", "போலீஸ்", "சண்டை", "चोरी", "पुलिस", "झगड़"],
}
# "High" rules are written from the label guide (docs/label_guide.md): danger to life or safety, an essential service gone
# 4+ days, or children / elderly / sick people affected. The same ideas are listed in every language we support.
HIGH_KEYWORDS = [
    # English
    "live wire", "sparking", "spark", "manhole", "burst", "flooding", "weapon", "ambulance", "critical", "fever",
    "emergency", "serious", "immediately", "fallen", "attacking", "fire", "knife", "threat", "electrocut", "shock",
    "dengue", "outbreak", "unconscious", "bleeding", "collapse", "danger", "armed", "gang",
    # Tamil
    "மின்கம்பி", "ஆபத்", "ஆயுத", "தீப்பொறி", "கத்தி", "மிரட்ட", "பயமுறு", "கவலைக்கிடம்", "உயிருக்கு", "டெங்கு",
    "வெடித்து", "அறுந்து", "விழக்கூடும்", "விழுந்துவிடு",
    # Tanglish (Tamil in English letters)
    "aabathu", "abathu", "abathaana", "bayama", "bayamuru", "theeppori", "kathi", "aayudh", "seriousa", "uyirukku",
    "vizha vaaippu", "vizhundhuduvaanga", "shock adikk",
    # Hindi
    "तार लटक", "खतरनाक", "गंभीर", "हथियार", "चिंगारी", "करंट", "आग लग", "चाकू", "धमकी", "जान को", "जान पर",
    "डेंगू", "खतरा", "टूटकर", "गिर सकता",
]
VULNERABLE_WORDS = [
    "children", "elderly", "elder", "old people", "senior citizen", "sick", "infant", "baby", "pregnant", "newborn",
    "kuzhandhai", "periyavanga", "vayasaanavanga", "vayasana", "குழந்தை", "முதியவர்", "முதியோர்", "வயதான", "கைக்குழந்தை",
    "बच्चे", "बच्चों", "बुजुर्ग", "बूढ़े", "बीमार",
]
REQUEST_WORDS = ["request", "please add", "please place", "please organise", "venum", "vendugiren",
                 "अनुरोध", "வேண்டுகிறேன்"]
TANGLISH_MARKERS = {"la", "naala", "irukku", "varala", "pannunga", "kuppai", "thanni", "paarunga", "illa",
                    "udane", "romba", "athigam", "vaingga", "pakkathula", "nadathunga", "podunga"}
# A number (digits or a number word in any supported language) followed by a "days" word.
NUMBER_WORDS = {
    **{w: 2 for w in ("two", "rendu", "இரண்டு", "दो")}, **{w: 3 for w in ("three", "moonu", "மூன்று", "तीन")},
    **{w: 4 for w in ("four", "naalu", "நான்கு", "चार")}, **{w: 5 for w in ("five", "anju", "aindhu", "ஐந்து", "पाँच", "पांच")},
    **{w: 6 for w in ("six", "aaru", "ஆறு", "छह", "छः")}, **{w: 7 for w in ("seven", "ezhu", "ஏழு", "सात")},
    **{w: 8 for w in ("eight", "ettu", "எட்டு", "आठ")}, **{w: 9 for w in ("nine", "onbadhu", "ஒன்பது", "नौ")},
    **{w: 10 for w in ("ten", "pathu", "பத்து", "दस")},
}
_NUM = "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True))
_UNIT = r"(?:days?|naal\S*|நாள்\S*|நாளா\S*|நாட்\S*|दिन\S*)"
DAYS_RE = re.compile(rf"(\d+|{_NUM})\s*{_UNIT}", re.IGNORECASE)
WEEK_RE = re.compile(r"(?:\b(?:a|one|1)\s+week\b|oru vaaram|ஒரு வாரம்|एक हफ्ते|एक सप्ताह)", re.IGNORECASE)
ESSENTIAL = ("water", "electricity", "sanitation", "health")

_model_cache = {}


def _model(target, kind):
    key = (target, kind)
    if key not in _model_cache:
        from . import models  # imported lazily so the keyword fallback works without scikit-learn
        try:
            _model_cache[key] = models.load(target, kind)
        except Exception:
            _model_cache[key] = None
    return _model_cache[key]


def _pick_kind(kind):
    """Embeddings models are the main system; fall back to TF-IDF, then to keyword rules."""
    if kind:
        return kind
    if _model("department", "hybrid") is not None:
        return "hybrid"
    return "emb" if _model("department", "emb") is not None else "tfidf"


def detect_language(text):
    if re.search(r"[஀-௿]", text):
        return "ta"
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    if re.search(r"[ఀ-౿]", text):
        return "te"
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if len(tokens & TANGLISH_MARKERS) >= 2:
        return "tanglish"
    return "en"


def _load_csv(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _find_ward(text, ward):
    wards = _load_csv("wards.csv")
    if ward:
        for w in wards:
            if w["ward"].lower() == ward.lower():
                return w["ward"]
    low = text.lower()
    for w in wards:
        if w["ward"].lower() in low or any(s.lower() in low for s in w["streets"].split("|")):
            return w["ward"]
    return None


def _clerk_for(ward):
    for c in _load_csv("clerks.csv"):
        if c["ward"] == ward:
            return c["clerk_id"]
    return None


def _days(text):
    best = 7 if WEEK_RE.search(text) else 0
    for m in DAYS_RE.finditer(text):
        tok = m.group(1).lower()
        best = max(best, int(tok) if tok.isdigit() else NUMBER_WORDS.get(tok, 0))
    return best


def _petitioner(text):
    m = re.search(r"-\s*([A-Z][a-z]+)\s*$", text.strip()) or re.search(r"(?:my name is|i am)\s+([A-Z][a-z]+)", text)
    return m.group(1) if m else ""


def keyword_predict(text, dept_hint=None):
    """The v0 keyword rules. Returns department, confidence, urgency, reason and whether a RULE fired for urgency."""
    low = text.lower()
    scores = {d: sum(1 for k in kws if k in low) for d, kws in DEPT_KEYWORDS.items()}
    dept, hits = max(scores.items(), key=lambda kv: kv[1])
    conf = 0.30 if hits == 0 else min(0.95, 0.60 + 0.15 * hits)
    if hits == 0:
        dept = "water"  # arbitrary fallback; confidence is low so it goes to review

    u_dept = dept_hint or dept
    days = _days(text)
    vulnerable = any(w in low for w in VULNERABLE_WORDS)
    high_hit = next((k for k in HIGH_KEYWORDS if k in low), None)
    rule = True
    if high_hit:
        urgency, reason = "high", f"Mentions a danger or emergency ('{high_hit}')"
    elif days >= 4 or vulnerable:
        why = f"{days} days without service" if days >= 4 else "children or elderly are affected"
        urgency, reason = ("high", f"Essential issue with {why}") if u_dept in ESSENTIAL \
            else ("mid", f"Service problem with {why}")
    elif any(w in low for w in REQUEST_WORDS):
        urgency, reason = "low", "Looks like a request or suggestion"
    else:
        urgency, reason, rule = "mid", "Service disrupted, no immediate danger found", False
    return dict(department=dept, dept_confidence=conf, urgency=urgency, reason=reason, rule_fired=rule)


def triage(text, ward=None, source="text", kind=None):
    """kind: None (best available), "hybrid", "avg", "emb" or "tfidf". Only the evaluation script passes it, to compare systems."""
    text = clean_text(text)
    if not text:
        raise ValueError("Petition text is empty")

    kw = keyword_predict(text)
    review = []

    kind = _pick_kind(kind)
    # final system: department by language-aware hybrid, urgency by the plain average of both models
    dept_model, urg_model = _model("department", kind), _model("urgency", "avg" if kind == "hybrid" else kind)
    if dept_model is not None:
        probs = dept_model.predict_proba([text])[0]
        best = probs.argmax()
        dept, conf = dept_model.classes_[best], float(probs[best])
        version = "v3-hybrid-dept+avg-urgency+rules" if kind == "hybrid" else f"v3-{kind}+rules"
    else:
        dept, conf = kw["department"], kw["dept_confidence"]
        version = "v0-keyword-stub"
    if conf < REVIEW_CONFIDENCE:
        review.append(f"low department confidence ({conf:.2f})")

    # urgency: re-run the rules with the final department (some rules only apply to essential services)
    kw = keyword_predict(text, dept_hint=dept)
    if kw["rule_fired"] or urg_model is None:
        urgency, reason = kw["urgency"], kw["reason"]
        if urg_model is not None:
            m_urg = urg_model.predict([text])[0]
            if m_urg != urgency:
                review.append(f"rules say {urgency} but model says {m_urg}")
    else:
        uprobs = urg_model.predict_proba([text])[0]
        i = uprobs.argmax()
        urgency = urg_model.classes_[i]
        reason = f"No danger or duration rule matched; model estimate ({uprobs[i]:.2f})"

    found_ward = _find_ward(text, ward)
    if found_ward is None:
        review.append("unknown ward")

    try:  # repeat complaints: earlier petitions in the same ward that look like the same problem
        from .duplicates import find_similar
        similar = find_similar(text, ward=found_ward, department=str(dept)) if found_ward else []
    except Exception:
        similar = []

    return {
        "text": text,
        "language": detect_language(text),
        "extracted": {"petitioner": _petitioner(text), "location": found_ward or "", "issue": short_issue(text)},
        "department": str(dept),
        "dept_confidence": round(conf, 2),
        "urgency": str(urgency),
        "urgency_reason": reason,
        "needs_review": bool(review),
        "review_reasons": review,
        "similar": similar,
        "clerk_id": _clerk_for(found_ward) if found_ward else None,
        "source": source,
        "model_version": version,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--ward", default=None)
    args = ap.parse_args()
    print(json.dumps(triage(args.text, ward=args.ward), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

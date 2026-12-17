"""Duplicate (repeat complaint) finder.

Idea: two petitions are duplicates if they describe the same problem AT THE SAME PLACE. We embed each petition
(meaning, works across languages) and require
    1. the same ward,
    2. the same department, and
    3. cosine similarity above a threshold.
The same-ward rule is a deliberate design choice: "no water in Ward 5" and "no water in Ward 12" are the same kind
of problem but not repeat complaints. The threshold is chosen on data/duplicate_pairs.csv (never on the test set).

    python -m src.duplicates      # evaluates on duplicate_pairs.csv, picks the threshold, saves it
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from .models import DATA, MODELS, read_rows

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD_FILE = MODELS / "duplicate_threshold.json"
DEFAULT_THRESHOLD = 0.70
FINAL_METHOD = "embeddings + same ward + same department"
_pool = None


def threshold():
    if THRESHOLD_FILE.exists():
        return json.loads(THRESHOLD_FILE.read_text())["threshold"]
    return DEFAULT_THRESHOLD


def _load_pool():
    global _pool
    if _pool is None:
        p = MODELS / "pool.joblib"
        _pool = joblib.load(p) if p.exists() else False
    return _pool


def find_similar(text, ward=None, department=None, k=3, exclude_id=None):
    """Top-k earlier petitions in the same ward (and department, if given) that look like duplicates.
    Returns [] if there is no pool."""
    pool = _load_pool()
    if not pool:
        return []
    from .embed import embed
    q = embed([text])[0]
    sims = pool["embeddings"] @ q
    out = []
    for i in np.argsort(-sims):
        if len(out) >= k or sims[i] < threshold():
            break
        if ward and pool["wards"][i] != ward:
            continue
        if department and pool["departments"][i] != department:
            continue
        if exclude_id and pool["ids"][i] == exclude_id:
            continue
        out.append({"id": pool["ids"][i], "score": round(float(sims[i]), 2), "text": pool["texts"][i]})
    return out


def evaluate_pairs():
    """Score every labelled pair, with and without the same-ward rule, and sweep thresholds."""
    from .embed import embed
    from .text_utils import clean_text
    rows = {r["id"]: r for r in read_rows("train.csv")}
    with open(DATA / "duplicate_pairs.csv", encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))
    ids = sorted({p["id_a"] for p in pairs} | {p["id_b"] for p in pairs})
    emb = dict(zip(ids, embed([clean_text(rows[i]["text"]) for i in ids])))
    y = np.array([int(p["is_duplicate"]) for p in pairs])
    sim = np.array([float(emb[p["id_a"]] @ emb[p["id_b"]]) for p in pairs])
    same_ward = np.array([rows[p["id_a"]]["ward"] == rows[p["id_b"]]["ward"] for p in pairs])
    same_dept = np.array([rows[p["id_a"]]["department"] == rows[p["id_b"]]["department"] for p in pairs])
    cross = np.array([rows[p["id_a"]]["language"] != rows[p["id_b"]]["language"] for p in pairs])

    def prf(pred):
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    table = []
    for t in np.arange(0.20, 0.96, 0.05):
        for name, pred in (("embeddings only", sim >= t), ("embeddings + same ward", (sim >= t) & same_ward),
                           ("embeddings + same ward + same department", (sim >= t) & same_ward & same_dept)):
            p, r, f1 = prf(pred)
            table.append([name, round(float(t), 2), round(p, 3), round(r, 3), round(f1, 3)])
    best = max((row for row in table if row[0] == FINAL_METHOD), key=lambda row: row[4])
    # recall on cross-language duplicates only, at the chosen threshold
    pred_best = (sim >= best[1]) & same_ward & same_dept
    cross_pos = (y == 1) & cross
    cross_recall = float(pred_best[cross_pos].mean()) if cross_pos.any() else float("nan")
    return table, best, cross_recall, int((y == 1).sum()), int((y == 0).sum())


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    table, best, cross_recall, npos, nneg = evaluate_pairs()
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "duplicates.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "threshold", "precision", "recall", "f1"])
        w.writerows(table)
    MODELS.mkdir(exist_ok=True)
    THRESHOLD_FILE.write_text(json.dumps({"threshold": best[1]}))
    print(f"{npos} duplicate pairs, {nneg} near-miss pairs")
    for name in ("embeddings only", "embeddings + same ward", FINAL_METHOD):
        b = max((r for r in table if r[0] == name), key=lambda r: r[4])
        print(f"  best {name:24s} threshold {b[1]:.2f}  precision {b[2]:.3f}  recall {b[3]:.3f}  F1 {b[4]:.3f}")
    print(f"chosen threshold {best[1]:.2f} ({FINAL_METHOD}); recall on cross-language duplicates {cross_recall:.3f}")


if __name__ == "__main__":
    main()

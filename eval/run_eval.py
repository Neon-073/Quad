"""Evaluate every stage on the HAND-MADE test set (data/test_handmade.csv).

    python -m src.models          # train first
    python eval/run_eval.py

Rule: nothing is tuned on this file. If you change a model after reading these numbers, you are tuning on the test set
and the numbers stop being honest. Tune on a validation split of train.csv instead.

Writes to eval/results/: summary.csv, by_language.csv, by_source.csv, routing.csv,
confusion_department.csv, errors.csv
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src import models
from src.text_utils import clean_text
from src.triage import keyword_predict, triage

OUT = ROOT / "eval" / "results"
DEPTS = ["water", "roads", "electricity", "sanitation", "health", "police"]
URGS = ["low", "mid", "high"]


def write_csv(name, header, rows):
    out = OUT / (sys.argv[1].replace(".csv", "") if len(sys.argv) > 1 and sys.argv[1] != "test_handmade.csv" else "")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    TEST_FILE = sys.argv[1] if len(sys.argv) > 1 else "test_handmade.csv"
    OUT_SUB = "" if TEST_FILE == "test_handmade.csv" else TEST_FILE.replace(".csv", "")
    test = models.read_rows(TEST_FILE)
    texts = [clean_text(r["text"]) for r in test]
    y_dept = [r["department"] for r in test]
    y_urg = [r["urgency"] for r in test]
    lang = np.array([r["language"] for r in test])
    src = np.array([r["source"] for r in test])

    dept_m, urg_m = models.load("department"), models.load("urgency")
    dept_e, urg_e = models.load("department", "emb"), models.load("urgency", "emb")
    if dept_m is None or urg_m is None or dept_e is None or urg_e is None:
        sys.exit("Models not found. Run: python -m src.models")

    # --- systems, all scored on the same petitions ---
    kw = [keyword_predict(t) for t in texts]
    systems = {
        "keyword_rules_v0": ([k["department"] for k in kw], [k["urgency"] for k in kw]),
        "tfidf_lr_only": (list(dept_m.predict(texts)), list(urg_m.predict(texts))),
        "embeddings_lr_only": (list(dept_e.predict(texts)), list(urg_e.predict(texts))),
    }
    for kind in ("tfidf", "emb", "avg"):
        tr_k = [triage(t, ward=r["ward"], kind=kind) for t, r in zip(texts, test)]
        systems[f"{kind}_plus_rules"] = ([t["department"] for t in tr_k], [t["urgency"] for t in tr_k])
    for kind in ("avg", "hybrid"):
        h_d, h_u = models.load("department", kind), models.load("urgency", kind)
        systems[f"{kind}_model_only"] = (list(h_d.predict(texts)), list(h_u.predict(texts)))
    t0 = time.perf_counter()
    tri = [triage(t, ward=r["ward"], kind="hybrid") for t, r in zip(texts, test)]
    seconds = (time.perf_counter() - t0) / len(texts)
    FINAL = "FINAL_hybrid_plus_rules"
    systems[FINAL] = ([t["department"] for t in tri], [t["urgency"] for t in tri])

    summary, by_lang, by_src = [], [], []
    for name, (pd_, pu_) in systems.items():
        pd_, pu_ = np.array(pd_), np.array(pu_)
        summary.append([
            name, len(test),
            round(accuracy_score(y_dept, pd_), 3), round(f1_score(y_dept, pd_, average="macro", labels=DEPTS, zero_division=0), 3),
            round(accuracy_score(y_urg, pu_), 3), round(f1_score(y_urg, pu_, average="macro", labels=URGS, zero_division=0), 3),
            round(precision_score(y_urg, pu_, labels=["high"], average="macro", zero_division=0), 3),
            round(recall_score(y_urg, pu_, labels=["high"], average="macro", zero_division=0), 3),
        ])
        for group, arr, store in (("language", lang, by_lang), ("source", src, by_src)):
            for g in sorted(set(arr)):
                idx = np.where(arr == g)[0]
                store.append([name, g, len(idx),
                              round(accuracy_score(np.array(y_dept)[idx], pd_[idx]), 3),
                              round(accuracy_score(np.array(y_urg)[idx], pu_[idx]), 3)])
    write_csv("summary.csv", ["system", "n", "dept_accuracy", "dept_macro_f1", "urgency_accuracy",
                              "urgency_macro_f1", "high_precision", "high_recall"], summary)
    write_csv("by_language.csv", ["system", "language", "n", "dept_accuracy", "urgency_accuracy"], by_lang)
    write_csv("by_source.csv", ["system", "source", "n", "dept_accuracy", "urgency_accuracy"], by_src)

    # --- confidence routing for the final system ---
    flagged = np.array([t["needs_review"] for t in tri])
    ok_both = np.array([t["department"] == d and t["urgency"] == u for t, d, u in zip(tri, y_dept, y_urg)])
    routing = [
        ["auto-handled", int((~flagged).sum()), round(float(ok_both[~flagged].mean()), 3) if (~flagged).any() else "",
         ],
        ["needs review", int(flagged.sum()), round(float(ok_both[flagged].mean()), 3) if flagged.any() else ""],
    ]
    write_csv("routing.csv", ["bucket", "n", "share_with_both_labels_correct"], routing)

    # --- confusion matrix and errors for the final system ---
    cm = confusion_matrix(y_dept, systems[FINAL][0], labels=DEPTS)
    write_csv("confusion_department.csv", ["true \\ predicted"] + DEPTS, [[d] + list(map(int, row)) for d, row in zip(DEPTS, cm)])
    errors = []
    for r, t in zip(test, tri):
        if t["department"] != r["department"] or t["urgency"] != r["urgency"]:
            errors.append([r["id"], r["language"], r["source"], r["text"], r["department"], t["department"],
                           t["dept_confidence"], r["urgency"], t["urgency"], t["urgency_reason"], "; ".join(t["review_reasons"])])
    write_csv("errors.csv", ["id", "language", "source", "text", "true_dept", "pred_dept", "dept_conf",
                             "true_urgency", "pred_urgency", "urgency_reason", "review_reasons"], errors)

    # --- print ---
    print(f"Test set: {TEST_FILE}, {len(test)} petitions\n")
    print(f"{'system':32s} {'dept acc':>8s} {'dept F1':>8s} {'urg acc':>8s} {'urg F1':>8s} {'high P':>7s} {'high R':>7s}")
    for s in summary:
        print(f"{s[0]:32s} {s[2]:8.3f} {s[3]:8.3f} {s[4]:8.3f} {s[5]:8.3f} {s[6]:7.3f} {s[7]:7.3f}")
    print("\nBy language (department accuracy / urgency accuracy):")
    for name in systems:
        cells = [f"{r[1]} {r[3]:.2f}/{r[4]:.2f}" for r in by_lang if r[0] == name]
        print(f"  {name:32s} " + "  ".join(cells))
    print("\nBy source (department accuracy / urgency accuracy):")
    for name in systems:
        cells = [f"{r[1]} {r[3]:.2f}/{r[4]:.2f}" for r in by_src if r[0] == name]
        print(f"  {name:32s} " + "  ".join(cells))
    print("\nConfidence routing (final system):")
    for r in routing:
        print(f"  {r[0]:14s} n={r[1]:4d}  both labels correct: {r[2]}")
    print(f"\nSpeed: {seconds * 1000:.1f} ms per petition (triage(), this laptop, includes CSV reads)")
    print(f"Errors written to eval/results/{OUT_SUB}/errors.csv ({len(errors)} petitions)")


if __name__ == "__main__":
    main()

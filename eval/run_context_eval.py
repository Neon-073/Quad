"""Evaluate the context classifier (E5 + IndicBERT) and the blend with the hybrid department model.

    python -m src.train_context            # train first
    python eval/run_context_eval.py

Measures, on petitions the classifier never trained on:
  * department accuracy: hybrid only, context only, and blends of the two
  * intent gate: accuracy on data/test_intent.csv, and the FALSE-REJECT rate, i.e. how often a clear petition from the
    three petition test sets is wrongly stopped and sent back for clarification (the mistake that matters most)
Writes eval/results/context_eval.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import models  # noqa: E402
from src.config import INTENT_MIN_CONFIDENCE  # noqa: E402
from src.context_classifier import blended_department, context_scores  # noqa: E402
from src.text_utils import clean_text  # noqa: E402

SETS = ["test_handmade.csv", "test_fresh.csv", "test_adversarial.csv"]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    out = []
    print("department accuracy (weight = share of the context model; 0 = hybrid only, 1 = context only)")
    print(f"{'set':22}" + "".join(f"w={w:<6}" for w in WEIGHTS))
    valid_total = valid_blocked = 0
    cache = {}
    for name in SETS:
        rows = models.read_rows(name)
        texts = [clean_text(r["text"]) for r in rows]
        scores = [context_scores(t) for t in texts]
        cache[name] = (rows, texts, scores)
        accs = []
        for w in WEIGHTS:
            hit = sum(blended_department(t, s["dept"], w)[0][0] == r["department"] for r, t, s in zip(rows, texts, scores))
            accs.append(hit / len(rows))
            out.append([name, "department_accuracy", f"w={w}", round(hit / len(rows), 3)])
        print(f"{name:22}" + "".join(f"{a:<8.3f}" for a in accs))
        blocked = sum(1 for s in scores if (lambda p: max(p, key=p.get) != "valid_petition" and p[max(p, key=p.get)] >= INTENT_MIN_CONFIDENCE)(s["intent"]))
        valid_total += len(rows)
        valid_blocked += blocked
        print(f"{'':22}clear petitions wrongly blocked by the intent gate: {blocked}/{len(rows)}")
        out.append([name, "false_reject", "", f"{blocked}/{len(rows)}"])

    rows = models.read_rows("test_intent.csv")
    ok = 0
    confusion = {}
    for r in rows:
        p = context_scores(clean_text(r["text"]))["intent"]
        top = max(p, key=p.get)
        pred = top if (top == "valid_petition" or p[top] >= INTENT_MIN_CONFIDENCE) else "valid_petition"
        ok += pred == r["intent"]
        confusion[(r["intent"], pred)] = confusion.get((r["intent"], pred), 0) + 1
    print(f"\nintent gate on data/test_intent.csv: {ok}/{len(rows)} = {ok / len(rows):.3f}")
    for (t, p), n in sorted(confusion.items()):
        print(f"   true {t:15} -> predicted {p:15} {n}")
    out.append(["test_intent.csv", "intent_accuracy", "", round(ok / len(rows), 3)])
    out.append(["all petition sets", "false_reject_rate", "", round(valid_blocked / valid_total, 4)])
    print(f"false-reject rate over all {valid_total} clear petitions: {valid_blocked / valid_total:.3f}")

    path = ROOT / "eval" / "results" / "context_eval.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["set", "measure", "setting", "value"]] + out)
    print("wrote", path)


if __name__ == "__main__":
    main()

"""Compare model combinations using ONLY training data (grouped cross-validation), never the test sets.

Folds are grouped by issue_id: the model is always scored on issues it has never seen in any wording, which mimics
real petitions better than a random split (the generator has only 24 issues, so a random split would be far too easy).

    python eval/compare_models.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.embed import embed
from src.models import make_pipeline_tfidf, read_rows
from src.text_utils import clean_text

rows = read_rows("train.csv")
X = [clean_text(r["text"]) for r in rows]
E = embed(X)
groups = np.array([r["issue_id"] for r in rows])
lang = np.array([r["language"] for r in rows])
LR = lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced", random_state=42)  # noqa: E731


def cv_probs(target):
    y = np.array([r[target] for r in rows])
    classes = sorted(set(y))
    out = {k: np.zeros((len(rows), len(classes))) for k in ("tfidf", "emb", "hstack3", "hstack6")}
    for tr, te in GroupKFold(n_splits=6).split(X, y, groups):
        tf = make_pipeline_tfidf().fit([X[i] for i in tr], y[tr])
        out["tfidf"][te] = tf.predict_proba([X[i] for i in te])
        out["emb"][te] = LR().fit(E[tr], y[tr]).predict_proba(E[te])
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True).fit([X[i] for i in tr])
        for k, s in (("hstack3", 3.0), ("hstack6", 6.0)):
            f = lambda idx: hstack([vec.transform([X[i] for i in idx]), csr_matrix(E[idx] * s)]).tocsr()  # noqa: E731
            out[k][te] = LR().fit(f(tr), y[tr]).predict_proba(f(te))
    for w in (0.3, 0.5, 0.7):
        out[f"avg_emb{w}"] = w * out["emb"] + (1 - w) * out["tfidf"]
    return y, np.array(classes), out


for target in ("department", "urgency"):
    y, classes, probs = cv_probs(target)
    print(f"\n{target.upper()}  (grouped CV on train.csv; accuracy)")
    print(f"{'candidate':14s} {'all':>6s} {'en':>6s} {'hi':>6s} {'ta':>6s} {'tanglish':>9s}  ta+tanglish")
    for name, p in probs.items():
        pred = classes[p.argmax(1)]
        acc = lambda m: float((pred[m] == y[m]).mean())  # noqa: E731
        tt = np.isin(lang, ["ta", "tanglish"])
        print(f"{name:14s} {acc(np.ones(len(y), bool)):6.3f} {acc(lang=='en'):6.3f} {acc(lang=='hi'):6.3f} "
              f"{acc(lang=='ta'):6.3f} {acc(lang=='tanglish'):9.3f}  {acc(tt):.3f}")

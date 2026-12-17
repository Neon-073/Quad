"""Department and urgency models. Two families, so we can show a before and after:

    tfidf : text -> TF-IDF over character n-grams -> logistic regression          (the BASELINE)
    emb   : text -> multilingual sentence embedding (meaning) -> logistic regression  (the IMPROVEMENT)

Train everything with:   python -m src.models
Models are saved in models/ (not committed to git).
"""
import csv
import warnings
from pathlib import Path

import joblib

# newer scikit-learn versions warn that the parameter name C is being renamed; harmless, so keep output clean
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from .text_utils import clean_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
SEED = 42
FILES = {"tfidf": "{t}_tfidf_lr.joblib", "emb": "{t}_emb_lr.joblib"}


def make_pipeline_tfidf():
    # Hyperparameters are fixed up front. Do NOT change them after looking at test-set scores;
    # if you want to tune, split a validation set out of train.csv and tune on that.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True),
        LogisticRegression(C=10, max_iter=3000, class_weight="balanced", random_state=SEED),
    )


def read_rows(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def train_all(with_embeddings=True):
    rows = read_rows("train.csv")
    X = [clean_text(r["text"]) for r in rows]
    MODELS.mkdir(exist_ok=True)
    for target in ("department", "urgency"):
        model = make_pipeline_tfidf()
        model.fit(X, [r[target] for r in rows])
        joblib.dump(model, MODELS / FILES["tfidf"].format(t=target))
        print(f"trained {target} TF-IDF model on {len(rows)} petitions")
    if not with_embeddings:
        return

    from .embclf import EmbeddingClassifier
    from .embed import embed
    E = embed(X)
    for target in ("department", "urgency"):
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced", random_state=SEED)
        clf.fit(E, [r[target] for r in rows])
        joblib.dump(EmbeddingClassifier(clf), MODELS / FILES["emb"].format(t=target))
        print(f"trained {target} embeddings model on {len(rows)} petitions")
    # the pool of "earlier petitions" the duplicate finder searches (later this is the database)
    joblib.dump(dict(ids=[r["id"] for r in rows], texts=X, wards=[r["ward"] for r in rows],
                     departments=[r["department"] for r in rows], embeddings=E), MODELS / "pool.joblib")
    print(f"saved duplicate-search pool of {len(rows)} petitions")


def load(target, kind="tfidf"):
    if kind in ("hybrid", "avg"):  # built from the two trained models, nothing extra to train or save
        a, b = load(target, "tfidf"), load(target, "emb")
        if a is None or b is None:
            return None
        from .embclf import CombinedClassifier
        return CombinedClassifier(a, b, kind)
    path = MODELS / FILES[kind].format(t=target)
    return joblib.load(path) if path.exists() else None


if __name__ == "__main__":
    train_all()

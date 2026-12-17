"""A classifier that takes TEXT in, embeds it, and classifies the embedding.

Lives in its own module so that saved models can be loaded from anywhere (pickle remembers the module path).
"""
from .embed import embed


class EmbeddingClassifier:
    def __init__(self, clf):
        self.clf = clf
        self.classes_ = clf.classes_

    def predict_proba(self, texts):
        return self.clf.predict_proba(embed(texts))

    def predict(self, texts):
        return self.clf.predict(embed(texts))


class CombinedClassifier:
    """Combines the TF-IDF model and the embeddings model. Both take raw text.

    mode "avg":    average the two probability tables (no tuning, equal weight).
    mode "hybrid": use TF-IDF for Tamil and Tanglish (it has seen many wordings of them and handles Tamil written in
                   English letters), and embeddings for English and Hindi (they understand meaning in those languages).
    """

    def __init__(self, tfidf, emb, mode):
        assert list(tfidf.classes_) == list(emb.classes_)
        self.tfidf, self.emb, self.mode, self.classes_ = tfidf, emb, mode, tfidf.classes_

    def predict_proba(self, texts):
        import numpy as np
        pt, pe = self.tfidf.predict_proba(texts), self.emb.predict_proba(texts)
        if self.mode == "avg":
            return (pt + pe) / 2
        from .triage import detect_language
        use_tfidf = np.array([detect_language(t) in ("ta", "tanglish", "te") for t in texts])[:, None]
        return np.where(use_tfidf, pt, pe)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]

"""Multilingual sentence embeddings.

An embedding is a list of numbers that captures the MEANING of a sentence, so "No water for five days" and the Tamil
sentence for the same thing end up close together. We use paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0).
The first run downloads the model (about 470 MB). After that it works fully offline.
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

NAME = "paraphrase-multilingual-MiniLM-L12-v2"
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        try:  # use the local copy if we have it, so no internet is needed at the demo
            _model = SentenceTransformer(NAME, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(NAME)
    return _model


def embed(texts, batch_size=64):
    """Return an (n, 384) float32 array of unit-length vectors, so a dot product is the cosine similarity."""
    return get_model().encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False).astype("float32")

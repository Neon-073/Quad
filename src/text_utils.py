"""Small text helpers shared by training, evaluation and triage()."""
import re
import unicodedata

# A leading [bracketed tag] such as "[Photo attached]" or "[फोटो संलग्न]" is a marker added when a petition came
# from an image or similar. It says nothing about the problem, so models should not see it.
_LEADING_TAG = re.compile(r"^\s*\[[^\]]{1,60}\]\s*")
_SPACES = re.compile(r"\s+")
# Greetings and labels people put in front of the real complaint.
_OPENERS = re.compile(r"^(?:hello(?: sir| madam)?|respected sir/madam|request|complaint|urgent)\s*[,:\-]\s*", re.I)
_SIGNATURE = re.compile(r"\s+-\s*[A-Z][a-z]+\s*$")
_WARD_MENTION = re.compile(r"[\s,]*\(?\bWard\s*\d+\b\)?\.?", re.I)


def clean_text(text):
    """Normalise unicode, drop a leading [tag], collapse whitespace. Keeps the wording otherwise."""
    text = unicodedata.normalize("NFC", text or "")
    text = _LEADING_TAG.sub("", text)
    return _SPACES.sub(" ", text).strip()


def short_issue(text, max_words=12):
    """One-line description of the issue: first sentence without greeting, signature or ward mention."""
    t = clean_text(text)
    t = _SIGNATURE.sub("", t)
    t = _WARD_MENTION.sub("", t)
    t = _OPENERS.sub("", t).strip()
    first = re.split(r"(?<=[.!?।])\s+", t)[0]
    return " ".join(first.split()[:max_words]).rstrip(".,;")

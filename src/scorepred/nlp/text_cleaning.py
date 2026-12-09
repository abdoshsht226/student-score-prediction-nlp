"""Text normalisation, tokenisation, stop-word removal and lemmatisation.

Two levels of preprocessing are offered on purpose:

* ``normalize_text`` – light, *meaning-preserving* cleanup (Unicode NFKC,
  unify quotes/whitespace). Used before every representation because essay
  scoring depends on style and mechanics: lower-casing, punctuation and
  function words carry signal about writing quality, so we do not strip them
  by default.
* ``LemmaTokenizer`` – aggressive normalisation (lower-case, drop
  punctuation, stop words and numbers, WordNet lemmatisation). Used only in
  the ``tfidf_lemma`` experiment to test whether it helps.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WS = re.compile(r"[ \t\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "})
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


def normalize_text(text: str) -> str:
    """Light normalisation that keeps case and punctuation."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).translate(_QUOTES)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def normalize_lower(text: str) -> str:
    """normalize_text + lower-casing, used as the vectorisers' preprocessor.

    Note: scikit-learn only lower-cases inside its *default* preprocessor, so
    when a custom preprocessor is supplied, lower-casing must happen here.
    """
    return normalize_text(text).lower()


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Regex word tokeniser: alphabetic words, keeps contractions (don't)."""
    toks = WORD_RE.findall(text or "")
    return [t.lower() for t in toks] if lowercase else toks


def split_sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in SENT_SPLIT_RE.split(text or "")) if s]


@lru_cache(maxsize=1)
def _lemmatizer():
    from nltk.stem import WordNetLemmatizer

    lem = WordNetLemmatizer()
    lem.lemmatize("test")  # raises LookupError early if WordNet is missing
    return lem


@lru_cache(maxsize=200_000)
def lemmatize(word: str) -> str:
    lem = _lemmatizer()
    # noun lemma first, then verb lemma (no POS tagger: keeps it fast and simple)
    w = lem.lemmatize(word, pos="n")
    return lem.lemmatize(w, pos="v")


class LemmaTokenizer:
    """Callable tokenizer for scikit-learn vectorizers (picklable)."""

    def __init__(self, remove_stopwords: bool = True, min_len: int = 2):
        self.remove_stopwords = remove_stopwords
        self.min_len = min_len

    def __call__(self, text: str) -> list[str]:
        out = []
        for tok in tokenize(text, lowercase=True):
            if len(tok) < self.min_len:
                continue
            if self.remove_stopwords and tok in STOP_WORDS:
                continue
            out.append(lemmatize(tok))
        return out

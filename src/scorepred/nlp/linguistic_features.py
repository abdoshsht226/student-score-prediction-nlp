"""Interpretable, hand-crafted linguistic features (stateless transformer).

These operationalise classic indicators from writing-assessment research:
length/fluency, lexical diversity and sophistication, syntactic complexity
(proxied by sentence length), organisation (paragraphing) and mechanics
(capitalisation, lower-case "i").
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from scorepred.nlp.text_cleaning import STOP_WORDS, normalize_text, split_sentences, tokenize

FEATURE_NAMES = [
    "log_n_words", "log_n_chars", "n_sentences", "n_paragraphs",
    "mean_sentence_len", "std_sentence_len", "mean_word_len",
    "pct_long_words", "type_token_ratio", "guiraud_index",
    "stopword_ratio", "comma_per_sentence", "punct_per_word",
    "pct_sentences_capitalised", "lowercase_i_rate",
]


def extract_features(text: str) -> list[float]:
    text = normalize_text(text)
    raw_tokens = tokenize(text, lowercase=False)
    tokens = [t.lower() for t in raw_tokens]
    n = len(tokens)
    sents = split_sentences(text)
    sent_lens = [len(tokenize(s)) for s in sents] or [0]
    paragraphs = [p for p in text.split("\n") if p.strip()]
    types = set(tokens)
    n_safe = max(n, 1)
    punct = sum(1 for ch in text if ch in ".,;:!?\"'()-")
    caps = [s for s in sents if s[:1].isalpha()]
    return [
        math.log1p(n),
        math.log1p(len(text)),
        float(len(sents)),
        float(len(paragraphs)),
        float(np.mean(sent_lens)),
        float(np.std(sent_lens)),
        float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        sum(len(t) > 6 for t in tokens) / n_safe,
        len(types) / n_safe,
        len(types) / math.sqrt(n_safe),          # length-robust diversity
        sum(t in STOP_WORDS for t in tokens) / n_safe,
        text.count(",") / max(len(sents), 1),
        punct / n_safe,
        (sum(s[0].isupper() for s in caps) / len(caps)) if caps else 0.0,
        sum(t == "i" for t in raw_tokens) / n_safe,
    ]


class LinguisticFeatures(BaseEstimator, TransformerMixin):
    """Map an iterable of texts to the FEATURE_NAMES matrix. No fitted state."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else X
        return np.asarray([extract_features(t) for t in texts], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to quantiles learned on the *training* data only."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)

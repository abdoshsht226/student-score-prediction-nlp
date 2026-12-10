"""Sentence-transformer essay embeddings as a scikit-learn transformer.

all-MiniLM-L6-v2 accepts at most 256 word-pieces, but essays average ~420
words (~550 word-pieces). Instead of truncating (which would discard the
conclusion) we split each essay into consecutive windows of
``chunk_words`` words, embed every window and average the window vectors
(mean pooling), then L2-normalise.

The transformer has no trainable state: the pretrained encoder is frozen,
so precomputing/caching embeddings cannot leak information from the test
set. A content-addressed cache (SHA-1 of model name + text) avoids
re-encoding the same essay inside cross-validation.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from scorepred.nlp.text_cleaning import normalize_text

_MODELS: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


def resolve_device(device: str = "auto") -> str:
    """'auto' -> 'cuda' when a CUDA build of PyTorch sees a GPU, else 'cpu'."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def _get_model(name: str, device: str = "auto"):
    device = resolve_device(device)
    with _LOCK:
        if (name, device) not in _MODELS:
            from sentence_transformers import SentenceTransformer

            _MODELS[(name, device)] = SentenceTransformer(name, device=device)
        return _MODELS[(name, device)]


def chunk_words(text: str, size: int) -> list[str]:
    words = normalize_text(text).split()
    if not words:
        return [""]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    device = "auto"  # class default keeps models pickled before this param loadable
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 chunk_words: int = 180, batch_size: int = 64,
                 cache_path: str | None = None, device: str = "auto"):
        self.model_name = model_name
        self.chunk_words = chunk_words
        self.batch_size = batch_size
        self.cache_path = cache_path
        self.device = device

    # -- cache helpers -----------------------------------------------------
    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model_name}|{self.chunk_words}|{text}".encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not hasattr(self, "_cache"):
            self._cache = {}
            try:
                usable = bool(self.cache_path) and Path(self.cache_path).is_file()
            except OSError:  # e.g. a path from another OS that is invalid here
                usable = False
            if usable:
                with np.load(self.cache_path) as z:
                    self._cache = dict(zip(z["keys"].tolist(), z["vecs"]))
        return self._cache

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        cache = self._load_cache()
        Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_path, keys=np.array(list(cache.keys())),
                 vecs=np.stack(list(cache.values())))

    def __getstate__(self):  # never pickle the cache or the torch model
        state = self.__dict__.copy()
        state.pop("_cache", None)
        return state

    # -- sklearn API -------------------------------------------------------
    def fit(self, X, y=None):
        return self

    def encode(self, texts) -> np.ndarray:
        model = _get_model(self.model_name, self.device)
        chunks, owner = [], []
        for i, t in enumerate(texts):
            for c in chunk_words(t, self.chunk_words):
                chunks.append(c)
                owner.append(i)
        vecs = model.encode(chunks, batch_size=self.batch_size, show_progress_bar=len(chunks) > 2000,
                            convert_to_numpy=True, normalize_embeddings=True)
        owner = np.asarray(owner)
        out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
        np.add.at(out, owner, vecs)
        out /= np.bincount(owner, minlength=len(texts))[:, None]
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out

    def transform(self, X):
        texts = list(X.iloc[:, 0] if isinstance(X, pd.DataFrame) else X)
        cache = self._load_cache()
        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            new = self.encode([texts[i] for i in missing])
            for i, v in zip(missing, new):
                cache[keys[i]] = v
        return np.stack([cache[k] for k in keys]).astype(np.float64)

    def get_feature_names_out(self, input_features=None):
        dim = 384
        if hasattr(self, "_cache") and self._cache:
            dim = len(next(iter(self._cache.values())))
        return np.asarray([f"emb_{i}" for i in range(dim)], dtype=object)

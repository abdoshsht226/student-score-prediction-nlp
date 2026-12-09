"""Warm the sentence-embedding cache for every essay (optional speed-up).

The encoder is pretrained and frozen (no fitting), so computing embeddings
for all essays up front does not leak test information; it only avoids
re-encoding the same essay in every cross-validation fold.
"""
import time

from scorepred.config import set_seed
from scorepred.data.load import load_essays
from scorepred.features import make_embedder

if __name__ == "__main__":
    set_seed()
    df = load_essays()
    emb = make_embedder()
    t = time.time()
    X = emb.transform(df["full_text"])
    emb.save_cache()
    print(f"[embeddings] {X.shape} in {time.time() - t:.0f}s -> {emb.cache_path}")

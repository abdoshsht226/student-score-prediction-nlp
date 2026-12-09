import numpy as np
import pytest

from scorepred.nlp import embeddings as emb_mod
from scorepred.nlp.embeddings import SentenceEmbedder, chunk_words


class FakeModel:
    calls = 0

    def encode(self, chunks, **kw):
        FakeModel.calls += 1
        out = np.array([[len(c.split()), 1.0, 0.0] for c in chunks], dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_chunking_covers_all_words():
    text = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_words(text, 180)
    assert [len(c.split()) for c in chunks] == [180, 180, 40]


def test_embedder_mean_pools_and_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(emb_mod, "_get_model", lambda name, device="auto": FakeModel())
    FakeModel.calls = 0
    e = SentenceEmbedder(chunk_words=10, cache_path=str(tmp_path / "c.npz"))
    texts = ["a " * 25, "b c d"]
    X1 = e.fit_transform(texts)
    assert X1.shape == (2, 3)
    assert np.allclose(np.linalg.norm(X1, axis=1), 1.0)
    X2 = e.transform(texts)          # served from cache, no new encode call
    assert FakeModel.calls == 1 and np.allclose(X1, X2)
    e.save_cache()
    e2 = SentenceEmbedder(chunk_words=10, cache_path=str(tmp_path / "c.npz"))
    assert np.allclose(e2.transform(texts), X1) and FakeModel.calls == 1


def test_embedder_pickles_without_cache(monkeypatch):
    import pickle

    monkeypatch.setattr(emb_mod, "_get_model", lambda name, device="auto": FakeModel())
    e = SentenceEmbedder()
    e.transform(["hello world"])
    assert "_cache" not in pickle.loads(pickle.dumps(e)).__dict__


@pytest.mark.slow
def test_real_minilm_model():
    pytest.importorskip("sentence_transformers")
    try:
        X = SentenceEmbedder().transform(["Students should learn at school.", "Cars pollute cities."])
    except OSError as exc:  # model not downloadable offline
        pytest.skip(str(exc))
    assert X.shape == (2, 384)

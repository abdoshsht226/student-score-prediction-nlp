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


@pytest.mark.parametrize("bad_path", ["x" * 300, "C:\\Users\\someone\\AppData\\" + "d" * 280 + "\\emb.npz"])
def test_embedder_ignores_unusable_cache_path(monkeypatch, bad_path):
    """A cache path that is invalid on this OS (e.g. a long Windows path read on
    Linux raises 'File name too long') must not break prediction."""
    monkeypatch.setattr(emb_mod, "_get_model", lambda name, device="auto": FakeModel())
    e = SentenceEmbedder(chunk_words=10, cache_path=bad_path)
    assert e.transform(["some essay text"]).shape == (1, 3)


def test_strip_cache_paths_reaches_fitted_transformers(monkeypatch, tmp_path, essays):
    """Regression: the fitted copies inside ColumnTransformer.transformers_ must lose
    their cache path too, not just the unfitted templates (bug found on deployment)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    from scorepred.features import _iter_components, build_preprocessor, input_columns, strip_cache_paths

    monkeypatch.setattr(emb_mod, "_get_model", lambda name, device="auto": FakeModel())
    pipe = Pipeline([("features", build_preprocessor(True, ("embed",), dense=True)), ("model", Ridge())])
    for obj in _iter_components(pipe):
        if isinstance(obj, SentenceEmbedder):
            obj.cache_path = str(tmp_path / "machine-specific.npz")
    pipe.fit(essays[input_columns()], essays["holistic_essay_score"])
    embedders = [o for o in _iter_components(pipe) if isinstance(o, SentenceEmbedder)]
    assert len(embedders) >= 2                       # template + fitted copy
    strip_cache_paths(pipe)
    assert all(e.cache_path is None for e in embedders)


def test_shipped_model_contains_no_cache_path():
    from pathlib import Path

    import joblib

    from scorepred.features import _iter_components

    path = Path(__file__).resolve().parents[1] / "models" / "final_model.joblib"
    if not path.exists():
        pytest.skip("final model not present")
    model = joblib.load(path)
    paths = [o.cache_path for o in _iter_components(model) if isinstance(o, SentenceEmbedder)]
    assert paths and all(p is None for p in paths)

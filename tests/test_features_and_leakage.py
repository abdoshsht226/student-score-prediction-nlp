import numpy as np
import pandas as pd
import pytest

from scorepred.features import build_preprocessor, input_columns
from scorepred.train import split_data


def test_split_is_reproducible_and_stratified(essays):
    tr1, te1 = split_data(essays, 42)
    tr2, te2 = split_data(essays, 42)
    assert te1["essay_id_comp"].tolist() == te2["essay_id_comp"].tolist()
    assert set(tr1["essay_id_comp"]).isdisjoint(te1["essay_id_comp"])
    p_tr = tr1["holistic_essay_score"].value_counts(normalize=True).sort_index()
    p_te = te1["holistic_essay_score"].value_counts(normalize=True).sort_index()
    assert (p_tr - p_te).abs().max() < 0.05


def test_tabular_preprocessing_handles_missing_and_unknown(essays):
    ct = build_preprocessor(tabular=True, text=(), dense=True)
    X = ct.fit_transform(essays[input_columns()])
    assert np.isfinite(X).all()
    new = essays[input_columns()].head(2).copy()
    new["prompt_name"] = "A prompt never seen in training"
    new["grade_level"] = np.nan
    Xn = ct.transform(new)
    assert np.isfinite(Xn).all() and Xn.shape[1] == X.shape[1]


def test_tfidf_vocabulary_is_learned_from_training_data_only(essays):
    """Leakage check: a word that occurs only in 'test' essays must not be in the vocabulary."""
    tr, te = split_data(essays, 42)
    te = te.copy()
    te["full_text"] = te["full_text"] + " zyxwvutleak"
    ct = build_preprocessor(tabular=False, text=("tfidf",))
    ct.fit(tr[input_columns()])
    vocab = ct.named_transformers_["tfidf"].vocabulary_
    assert not any("zyxwvutleak" in v for v in vocab)
    ct.transform(te[input_columns()])  # transform must not refit
    assert ct.named_transformers_["tfidf"].vocabulary_ == vocab


def test_dense_flag_rejects_sparse_text():
    with pytest.raises(ValueError):
        build_preprocessor(tabular=True, text=("tfidf",), dense=True)


def test_unknown_representation():
    with pytest.raises(ValueError):
        build_preprocessor(tabular=False, text=("word2vec",))


def test_vectorizer_vocabularies_are_lowercased(essays):
    """Regression test: a custom preprocessor disables sklearn's own lower-casing."""
    ct = build_preprocessor(tabular=False, text=("bow", "tfidf", "tfidf_lemma"))
    ct.fit(essays[input_columns()])
    for name in ("bow", "tfidf", "tfidf_lemma"):
        vocab = ct.named_transformers_[name].vocabulary_
        assert vocab and all(t == t.lower() for t in vocab), name

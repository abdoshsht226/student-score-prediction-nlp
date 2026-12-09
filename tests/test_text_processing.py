import numpy as np

from scorepred.nlp.linguistic_features import FEATURE_NAMES, LinguisticFeatures, Winsorizer, extract_features
from scorepred.nlp.text_cleaning import LemmaTokenizer, normalize_text, split_sentences, tokenize


def test_normalize_text_keeps_case_and_punctuation():
    s = normalize_text("  Hello   “World”!\r\n\r\n\r\n\r\nNext ")
    assert s == 'Hello "World"!\n\nNext'


def test_tokenize_keeps_contractions_and_drops_numbers():
    assert tokenize("I don't like 42 cars.") == ["i", "don't", "like", "cars"]
    assert tokenize("I Agree", lowercase=False) == ["I", "Agree"]


def test_split_sentences():
    assert split_sentences("One. Two! Three?\nFour") == ["One.", "Two!", "Three?", "Four"]


def test_lemma_tokenizer_removes_stopwords_and_lemmatizes():
    toks = LemmaTokenizer()("The students were studying their cars")
    assert "the" not in toks and "were" not in toks
    assert "student" in toks and "car" in toks and "study" in toks


def test_linguistic_features_shape_and_values():
    f = dict(zip(FEATURE_NAMES, extract_features("This is good. i think it is good.\n\nAnother paragraph here.")))
    assert len(f) == len(FEATURE_NAMES)
    assert f["n_sentences"] == 3 and f["n_paragraphs"] == 2
    assert 0 < f["type_token_ratio"] <= 1
    assert f["lowercase_i_rate"] > 0
    X = LinguisticFeatures().fit_transform(["a b c.", "Longer text with more words here."])
    assert X.shape == (2, len(FEATURE_NAMES)) and np.isfinite(X).all()


def test_linguistic_features_empty_text_is_safe():
    assert np.isfinite(extract_features("")).all()


def test_winsorizer_uses_training_quantiles_only():
    w = Winsorizer(0.0, 1.0).fit(np.array([[0.0], [10.0]]))
    assert w.transform(np.array([[-5.0], [50.0]])).ravel().tolist() == [0.0, 10.0]

import numpy as np

from scorepred.data.load import clean_essays


def test_aggregates_to_one_row_per_essay(raw_frame):
    rep = {}
    df = clean_essays(raw_frame, rep)
    assert df["essay_id_comp"].is_unique
    assert rep["raw_rows"] == len(raw_frame)
    assert rep["essays"] == raw_frame["essay_id_comp"].nunique()


def test_duplicates_and_invalid_targets_removed(essays):
    assert essays["full_text"].is_unique
    assert "BAD" not in set(essays["essay_id_comp"])
    assert essays["holistic_essay_score"].between(1, 6).all()


def test_blank_strings_become_missing(essays):
    assert not (essays["ell_status"].astype(str).str.strip() == "").any()
    assert essays["ell_status"].isna().any()


def test_types_and_word_count(essays):
    assert essays["grade_level"].dtype.kind == "f"
    assert essays["holistic_essay_score"].dtype.kind == "i"
    expected = essays["full_text"].str.split().str.len()
    assert np.array_equal(essays["word_count"].values, expected.values)

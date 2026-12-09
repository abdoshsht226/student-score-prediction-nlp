"""Shared fixtures. The fixture corpus below is SYNTHETIC test data generated
on the fly; it only mimics the raw PERSUADE schema so the pipeline can be
tested without downloading the real dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

WORDS_SIMPLE = "the a good bad thing car phone school student people think like make help".split()
WORDS_RICH = ("consequently furthermore substantial evidence demonstrates significant perspective "
              "considerable advantageous detrimental communication collaboration").split()
PROMPTS = ["Distance learning", "Car-free cities", "Exploring Venus"]


def make_essay(rng, score: int) -> str:
    n_words = int(150 + 60 * score + rng.integers(0, 40))
    vocab = WORDS_SIMPLE + WORDS_RICH[: 2 * score]
    words = rng.choice(vocab, size=n_words)
    sents, i = [], 0
    while i < n_words:
        k = int(rng.integers(6, 10 + 2 * score))
        s = " ".join(words[i:i + k])
        sents.append((s[:1].upper() + s[1:] if score > 2 else s) + ".")
        i += k
    paras = [" ".join(sents[j:j + 4]) for j in range(0, len(sents), 4)]
    return "\n\n".join(paras)


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    """Discourse-level rows (2 per essay) like the real raw CSV."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(240):
        score = int(rng.integers(1, 7))
        essay = make_essay(rng, score)
        base = {
            "essay_id_comp": f"E{i:04d}", "full_text": essay, "holistic_essay_score": score,
            "provider": "Synthetic", "task": "Independent" if i % 2 else "Text dependent",
            "prompt_name": PROMPTS[i % 3], "gender": "F" if i % 2 else "M",
            "grade_level": float(6 + i % 7) if i % 11 else np.nan,
            "ell_status": ("Yes" if score < 3 else "No") if i % 9 else " ",
            "race_ethnicity": "White", "economically_disadvantaged":
                "Economically disadvantaged" if i % 4 == 0 else ("Not economically disadvantaged" if i % 5 else np.nan),
            "student_disability_status": np.nan,
        }
        rows += [base, dict(base)]
    # an exact duplicate essay under a new id and an invalid score row
    rows.append({**rows[0], "essay_id_comp": "DUP"})
    rows.append({**rows[2], "essay_id_comp": "BAD", "full_text": "x " * 200, "holistic_essay_score": 9})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def essays(raw_frame):
    from scorepred.data.load import clean_essays

    return clean_essays(raw_frame)


@pytest.fixture(scope="session")
def fitted_pipeline(essays):
    """A small but complete training pipeline (tabular + TF-IDF + linguistic, Ridge)."""
    from scorepred.features import input_columns
    from scorepred.train import make_pipeline

    pipe, _ = make_pipeline(True, ("tfidf", "ling"), "ridge", False)
    pipe.set_params(model__alpha=1.0)
    train = essays.iloc[:180]
    pipe.fit(train[input_columns()], train["holistic_essay_score"])
    return pipe


@pytest.fixture(scope="session")
def predictor(fitted_pipeline):
    from scorepred.predict import ScorePredictor

    return ScorePredictor(fitted_pipeline, {"test_metrics": {"RMSE": 0.6}})

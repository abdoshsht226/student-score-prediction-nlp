"""Inference: input validation + prediction with the saved training pipeline.

The saved object is the *complete* scikit-learn Pipeline (imputers, encoders,
TF-IDF/linguistic/embedding features, model) that was fitted during
training, so inference applies exactly the same preprocessing.

CLI example:
    python -m scorepred.predict --text-file essay.txt --grade 10 \
        --task Independent --prompt "Distance learning"
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scorepred.config import get_path, load_config
from scorepred.metrics import clip_scores

MIN_WORDS, MAX_WORDS = 30, 10_000
TRAIN_MIN_WORDS, TRAIN_MAX_WORDS = 144, 1656   # range observed in the corpus
VALID_GRADES = range(6, 13)

# SAT-style holistic rubric used by PERSUADE 2.0 (see the corpus repository)
RUBRIC = {
    1: "very little or no mastery",
    2: "little mastery",
    3: "developing mastery",
    4: "adequate mastery",
    5: "reasonably consistent mastery",
    6: "clear and consistent mastery",
}


class ValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class Prediction:
    score: float                 # continuous prediction clipped to [1, 6]
    rounded_score: int           # nearest rubric level
    rubric_level: str
    typical_error: float | None  # test RMSE of the model
    warnings: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


class ScorePredictor:
    def __init__(self, model, metadata: dict | None = None):
        self.model = model
        self.metadata = metadata or {}
        cfg = load_config()
        self.text_col = cfg["text_column"]
        self.numeric = cfg["features"]["numeric"]
        self.categorical = cfg["features"]["categorical"]
        self.columns = self.numeric + self.categorical + [self.text_col]
        self.categories = self._known_categories()

    @classmethod
    def load(cls, model_path: str | Path | None = None) -> "ScorePredictor":
        models_dir = get_path("models_dir", create=False)
        model_path = Path(model_path or models_dir / "final_model.joblib")
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found - run `python -m scorepred.train` first")
        meta_path = model_path.with_name("model_metadata.json")
        meta = json.load(open(meta_path)) if meta_path.exists() else {}
        return cls(joblib.load(model_path), meta)

    def _known_categories(self) -> dict[str, list[str]]:
        """Read the category levels learned by the fitted OneHotEncoder."""
        try:
            ct = self.model.named_steps["features"]
            enc = ct.named_transformers_["cat"].named_steps["onehot"]
            return {c: [v for v in cats if v != "Missing"] for c, cats in zip(self.categorical, enc.categories_)}
        except (KeyError, AttributeError):
            return {}

    # ------------------------------------------------------------------ #
    def validate(self, record: dict) -> tuple[dict, list[str]]:
        """Return (clean_record, warnings) or raise ValidationError."""
        errors, warns, clean = [], [], {}
        text = record.get(self.text_col)
        if _is_missing(text) or not isinstance(text, str):
            errors.append("Essay text is required.")
        else:
            text = text.strip()
            n = len(text.split())
            if n < MIN_WORDS:
                errors.append(f"Essay text is too short ({n} words); at least {MIN_WORDS} words are required.")
            elif n > MAX_WORDS:
                errors.append(f"Essay text is too long ({n} words); the maximum is {MAX_WORDS}.")
            elif n < TRAIN_MIN_WORDS or n > TRAIN_MAX_WORDS:
                warns.append(f"Essay length ({n} words) is outside the range seen in training "
                             f"({TRAIN_MIN_WORDS}-{TRAIN_MAX_WORDS}); the prediction is less reliable.")
        clean[self.text_col] = text

        for col in self.numeric:
            v = record.get(col)
            if _is_missing(v):
                clean[col] = np.nan
                warns.append(f"'{col}' not provided; it will be imputed with the training median.")
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a number, got {v!r}.")
                continue
            if col == "grade_level" and (not fv.is_integer() or int(fv) not in VALID_GRADES):
                errors.append(f"grade_level must be an integer between 6 and 12, got {v!r}.")
            clean[col] = fv

        for col in self.categorical:
            v = record.get(col)
            if _is_missing(v):
                clean[col] = np.nan
                continue
            v = str(v).strip()
            known = self.categories.get(col)
            if known and v not in known:
                errors.append(f"'{col}' value {v!r} is not one of {known}.")
            clean[col] = v
        if errors:
            raise ValidationError(errors)
        return clean, warns

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        return clip_scores(self.model.predict(frame[self.columns]))

    def predict(self, record: dict) -> Prediction:
        clean, warns = self.validate(record)
        score = float(self.predict_frame(pd.DataFrame([clean]))[0])
        rounded = int(np.clip(np.rint(score), 1, 6))
        rmse = self.metadata.get("test_metrics", {}).get("RMSE")
        return Prediction(round(score, 3), rounded, RUBRIC[rounded], rmse, warns)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predict a holistic essay score (1-6).")
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--grade", type=int)
    ap.add_argument("--task", choices=["Independent", "Text dependent"])
    ap.add_argument("--prompt")
    ap.add_argument("--ell", choices=["Yes", "No"])
    ap.add_argument("--econ", choices=["Economically disadvantaged", "Not economically disadvantaged"])
    a = ap.parse_args(argv)
    rec = {"full_text": Path(a.text_file).read_text(encoding="utf-8"), "grade_level": a.grade, "task": a.task,
           "prompt_name": a.prompt, "ell_status": a.ell, "economically_disadvantaged": a.econ}
    print(json.dumps(ScorePredictor.load().predict(rec).to_dict(), indent=2))


if __name__ == "__main__":
    main()

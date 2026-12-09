"""Load the raw PERSUADE 2.0 CSV and turn it into a clean essay-level table.

The raw file has one row per *discourse element* (≈173k rows); essay-level
fields are repeated on every row. We keep one row per essay and only the
columns needed for this project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scorepred.config import load_config, processed_path, raw_csv_path

ESSAY_COLUMNS = [
    "essay_id_comp", "full_text", "holistic_essay_score", "provider", "task",
    "prompt_name", "gender", "grade_level", "ell_status", "race_ethnicity",
    "economically_disadvantaged", "student_disability_status",
]
CATEGORICAL_COLUMNS = [
    "provider", "task", "prompt_name", "gender", "ell_status", "race_ethnicity",
    "economically_disadvantaged", "student_disability_status",
]


def load_raw(path=None, usecols=ESSAY_COLUMNS) -> pd.DataFrame:
    return pd.read_csv(path or raw_csv_path(), usecols=usecols, low_memory=False)


def clean_essays(raw: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Aggregate to essay level and fix data-quality issues.

    Steps (each is logged in ``report`` if a dict is supplied):
      1. one row per essay (``essay_id_comp``)
      2. strip whitespace; blank strings -> NaN (e.g. ``ell_status == ' '``)
      3. correct dtypes (grade_level -> nullable float, categoricals -> str)
      4. drop exact duplicate essay texts
      5. drop rows with a missing / out-of-range target or empty text
      6. recompute word counts from the text (the shipped ``essay_word_count``
         column is corrupted for some essays, so it is not used)
    """
    cfg = load_config()
    lo, hi = cfg["score_range"]
    rep = report if report is not None else {}
    rep["raw_rows"] = int(len(raw))

    df = raw.drop_duplicates("essay_id_comp").copy()
    rep["essays"] = int(len(df))

    for c in CATEGORICAL_COLUMNS:
        if c in df:
            s = df[c].astype("string").str.strip().replace("", pd.NA)
            df[c] = s.to_numpy(dtype=object, na_value=np.nan)
    rep["blank_strings_converted"] = True

    df["grade_level"] = pd.to_numeric(df["grade_level"], errors="coerce")
    df["full_text"] = df["full_text"].astype(str).str.replace("\r\n", "\n").str.strip()
    df["holistic_essay_score"] = pd.to_numeric(df["holistic_essay_score"], errors="coerce")

    before = len(df)
    df = df.drop_duplicates("full_text")
    rep["duplicate_texts_dropped"] = int(before - len(df))

    before = len(df)
    df = df[df["holistic_essay_score"].between(lo, hi) & (df["full_text"].str.len() > 0)]
    rep["invalid_rows_dropped"] = int(before - len(df))
    df["holistic_essay_score"] = df["holistic_essay_score"].astype(int)

    df["word_count"] = df["full_text"].str.split().str.len().astype(int)
    rep["final_rows"] = int(len(df))
    rep["missing_fraction"] = {c: round(float(v), 4) for c, v in df.isna().mean().items()}
    return df.reset_index(drop=True)


def build_processed(save: bool = True) -> pd.DataFrame:
    rep: dict = {}
    df = clean_essays(load_raw(), rep)
    if save:
        df.to_parquet(processed_path(), index=False)
        print(f"[load] saved {len(df)} essays -> {processed_path()}")
    print(f"[load] cleaning report: {rep}")
    return df


def load_essays() -> pd.DataFrame:
    """Return the cleaned essay table, building it from the raw CSV if needed."""
    p = processed_path()
    if p.exists():
        return pd.read_parquet(p)
    return build_processed(save=True)


if __name__ == "__main__":
    build_processed()

"""Shared helpers for the Streamlit pages (paths, cached resources)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # works even without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from scorepred.predict import ScorePredictor  # noqa: E402

RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "final_model.joblib"

MODEL_LABELS = {"dummy_mean": "Dummy (mean)", "linear_regression": "Linear regression", "ridge": "Ridge",
                "random_forest": "Random forest", "hist_gradient_boosting": "Hist. gradient boosting"}


@st.cache_resource(show_spinner="Loading the trained model…")
def get_predictor() -> ScorePredictor:
    """Loaded once per server process and shared across sessions."""
    return ScorePredictor.load(MODEL_PATH)


@st.cache_data
def read_csv(name: str) -> pd.DataFrame | None:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_json(name: str) -> dict | None:
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def figure(name: str, caption: str | None = None) -> None:
    p = FIGURES / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure `{name}` not found - run `python -m scorepred.evaluate`.")


def page_setup(title: str) -> None:
    st.set_page_config(page_title=f"{title} · Essay Score Prediction", page_icon="📝", layout="wide")

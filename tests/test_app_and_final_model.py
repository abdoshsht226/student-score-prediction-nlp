"""Integration tests against the real trained artefacts (skipped if absent)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "final_model.joblib"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="trained model not present")


@needs_model
@pytest.mark.slow
def test_final_model_reproduces_reported_test_metrics():
    import json

    from scorepred.config import processed_path
    from scorepred.data.load import load_essays
    from scorepred.metrics import regression_report
    from scorepred.predict import ScorePredictor
    from scorepred.train import split_data

    if not processed_path().exists():
        pytest.skip("processed dataset not present")
    meta = json.load(open(ROOT / "models" / "model_metadata.json"))
    _, test = split_data(load_essays(), meta["seed"])
    sub = test.sample(300, random_state=0)
    p = ScorePredictor.load()
    r = regression_report(sub["holistic_essay_score"], p.predict_frame(sub))
    assert abs(r["RMSE"] - meta["test_metrics"]["RMSE"]) < 0.08


@needs_model
@pytest.mark.slow
def test_streamlit_pages_start_and_predict():
    from streamlit.testing.v1 import AppTest

    for page in ["Home.py", "pages/2_Data_Exploration.py", "pages/3_Model_Performance.py",
                 "pages/4_About_the_Project.py"]:
        at = AppTest.from_file(str(ROOT / "app" / page), default_timeout=120).run()
        assert not at.exception, f"{page}: {at.exception}"

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Student_Prediction.py"), default_timeout=300).run()
    assert not at.exception
    at.checkbox[0].check()
    at.button[0].click().run()
    assert not at.exception
    assert any("Predicted score" in m.label for m in at.metric)

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Student_Prediction.py"), default_timeout=300).run()
    at.text_area[0].input("Too short essay.")
    at.button[0].click().run()
    assert any("too short" in e.value for e in at.error)

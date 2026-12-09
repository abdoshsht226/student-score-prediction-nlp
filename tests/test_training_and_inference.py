import joblib
import numpy as np
import pytest

from scorepred.features import input_columns
from scorepred.metrics import clip_scores, regression_report
from scorepred.predict import ValidationError


def test_regression_report_known_values():
    r = regression_report([1, 2, 3, 4], [1, 2, 3, 6])
    assert r["MAE"] == pytest.approx(0.5)
    assert r["MSE"] == pytest.approx(1.0)
    assert r["RMSE"] == pytest.approx(1.0)
    assert r["exact_acc"] == pytest.approx(0.75)
    assert clip_scores([-3, 9]).tolist() == [1, 6]


def test_model_learns_signal_beyond_baseline(essays, fitted_pipeline):
    test = essays.iloc[180:]
    pred = fitted_pipeline.predict(test[input_columns()])
    rmse = regression_report(test["holistic_essay_score"], pred)["RMSE"]
    baseline = regression_report(test["holistic_essay_score"],
                                 np.full(len(test), essays.iloc[:180]["holistic_essay_score"].mean()))["RMSE"]
    assert rmse < baseline


def test_save_load_roundtrip_gives_identical_predictions(tmp_path, essays, fitted_pipeline):
    X = essays.iloc[180:][input_columns()]
    path = tmp_path / "m.joblib"
    joblib.dump(fitted_pipeline, path)
    again = joblib.load(path)
    assert np.allclose(fitted_pipeline.predict(X), again.predict(X))


def test_predictor_on_unseen_record(predictor, essays):
    rec = essays.iloc[200][input_columns()].to_dict()
    out = predictor.predict(rec)
    assert 1 <= out.score <= 6 and out.rounded_score in range(1, 7)
    assert out.rubric_level and out.typical_error == 0.6


def test_predictor_matches_pipeline(predictor, fitted_pipeline, essays):
    """Training and inference paths must produce the same number."""
    row = essays.iloc[[205]][input_columns()]
    direct = float(clip_scores(fitted_pipeline.predict(row))[0])
    assert predictor.predict(row.iloc[0].to_dict()).score == pytest.approx(direct, abs=1e-3)


@pytest.mark.parametrize("patch, msg", [
    ({"full_text": ""}, "required"),
    ({"full_text": "too short"}, "too short"),
    ({"grade_level": 15}, "between 6 and 12"),
    ({"grade_level": "ten"}, "must be a number"),
    ({"task": "Poetry"}, "not one of"),
])
def test_validation_errors(predictor, essays, patch, msg):
    rec = {**essays.iloc[0][input_columns()].to_dict(), **patch}
    with pytest.raises(ValidationError) as exc:
        predictor.predict(rec)
    assert any(msg in e for e in exc.value.errors)


def test_missing_optional_fields_are_imputed_with_warning(predictor, essays):
    rec = {"full_text": essays.iloc[0]["full_text"]}
    out = predictor.predict(rec)
    assert 1 <= out.score <= 6
    assert any("imputed" in w for w in out.warnings)


def test_out_of_range_length_warns(predictor):
    out = predictor.predict({"full_text": "word " * 60, "grade_level": 8})
    assert any("outside the range" in w for w in out.warnings)

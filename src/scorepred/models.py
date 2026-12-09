"""Model zoo and hyper-parameter search spaces."""
from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from scorepred.config import load_config


def model_space(name: str):
    """Return (estimator, param_grid) where grid keys target the 'model' step."""
    seed = load_config()["seed"]
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean"), {}
    if name == "linear_regression":
        return LinearRegression(), {}
    if name == "ridge":
        return Ridge(random_state=seed), {"model__alpha": [0.1, 0.3, 1, 3, 10, 30, 100]}
    if name == "random_forest":
        return (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1),
                {"model__max_features": [0.33, "sqrt"], "model__min_samples_leaf": [2, 5]})
    if name == "hist_gradient_boosting":
        return (HistGradientBoostingRegressor(max_iter=600, early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=30, random_state=seed),
                {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [15, 31],
                 "model__l2_regularization": [0.0, 1.0]})
    raise ValueError(name)


MODEL_NAMES = ["dummy_mean", "linear_regression", "ridge", "random_forest", "hist_gradient_boosting"]

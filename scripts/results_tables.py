"""Print markdown tables generated from reports/results/*.csv|json.

Used to fill the documentation so that every number in README /
PROJECT_REPORT comes straight from the experiment outputs.
"""
import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "reports" / "results"
LAB = {"dummy_mean": "Dummy (mean)", "linear_regression": "Linear regression", "ridge": "Ridge",
       "random_forest": "Random forest", "hist_gradient_boosting": "Hist. gradient boosting"}


def md(df):
    return df.to_markdown(index=False, floatfmt=".3f")


e1 = pd.read_csv(RES / "exp1_results.csv").sort_values("cv_rmse_mean")
print("## exp1\n" + md(e1.assign(representation=e1.config.str[2:])[
    ["representation", "cv_rmse_mean", "cv_rmse_std", "test_MAE", "test_RMSE", "test_R2", "best_params"]]))
e2 = pd.read_csv(RES / "exp2_results.csv").sort_values("cv_rmse_mean")
e2["model"] = e2["model"].map(LAB)
print("\n## exp2\n" + md(e2[["config", "model", "cv_rmse_mean", "cv_rmse_std", "test_MAE", "test_MSE",
                             "test_RMSE", "test_R2", "test_QWK"]]))
print("\n## train vs cv\n" + md(e2[["config", "model", "cv_train_rmse_mean", "cv_rmse_mean", "test_RMSE",
                                     "best_params"]]))
ev = json.load(open(RES / "evaluation_summary.json"))
print("\n## best per block\n" + md(pd.DataFrame(ev["best_per_block"]).T.reset_index()))
print("\n## bootstrap\n" + md(pd.DataFrame(ev["bootstrap"]).T.reset_index()))
print("\n## final\n", json.dumps(ev["final_model"]["test_metrics"], indent=1), ev["final_model"]["selected_config"],
      ev["final_model"]["selected_model"], ev["final_model"]["best_params"])
print("\n## reloaded\n", ev["reloaded_model_test"])
print("\n## error by score\n" + md(pd.read_csv(RES / "error_by_true_score.csv")))
print("\n## permutation\n" + md(pd.read_csv(RES / "permutation_importance.csv")))
print("\n## prompt holdout\n" + md(pd.DataFrame(ev.get("prompt_holdout", {})).T.reset_index()))
print("\n## fairness\n" + md(pd.read_csv(RES / "fairness_audit.csv")))
print("\n## by prompt\n" + md(pd.read_csv(RES / "error_by_prompt.csv")))
print("\n## ridge terms\n", ev["ridge_top_positive_terms"], "\n", ev["ridge_top_negative_terms"], "\n",
      ev["ridge_linguistic_coefs"])

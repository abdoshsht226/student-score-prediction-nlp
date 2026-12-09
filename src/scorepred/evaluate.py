"""Post-hoc evaluation of the trained models on the locked test set.

Reads the artefacts written by ``scorepred.train`` and produces figures and
machine-readable result files:

* model comparison (exp1 text representations, exp2 A/B/C x model families)
* predicted-vs-actual, residuals, error by true score and by prompt
* paired bootstrap confidence intervals for the NLP contribution
* permutation importance of each raw input column for the final model
* most influential n-grams / linguistic features (interpretable Ridge model)
* fairness audit: errors by protected groups that the model never sees
* prompt-holdout generalisation (exp3)

Usage: python -m scorepred.evaluate
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from scorepred.config import get_path, load_config, set_seed
from scorepred.data.load import load_essays
from scorepred.features import embedding_cache_path, input_columns
from scorepred.metrics import clip_scores, clipped_rmse_scorer, regression_report
from scorepred.plotting import BLOCK_COLORS, NEUTRAL, SERIES, TEXT_2, apply_style, plt, save
from scorepred.train import make_pipeline, split_data

BLOCK_NAMES = {"A": "A: tabular only", "B": "B: text only", "C": "C: tabular + text"}
MODEL_LABELS = {"dummy_mean": "Dummy (mean)", "linear_regression": "Linear regression", "ridge": "Ridge",
                "random_forest": "Random forest", "hist_gradient_boosting": "Hist. gradient boosting"}


def bootstrap_diff(y, p1, p2, n=2000, seed=42):
    """Paired bootstrap of RMSE(p1) - RMSE(p2). Negative => p1 better."""
    rng = np.random.default_rng(seed)
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    idx = rng.integers(0, len(y), size=(n, len(y)))
    r1 = np.sqrt(((y[idx] - p1[idx]) ** 2).mean(1))
    r2 = np.sqrt(((y[idx] - p2[idx]) ** 2).mean(1))
    d = r1 - r2
    return {"rmse_diff": float(np.sqrt(((y - p1) ** 2).mean()) - np.sqrt(((y - p2) ** 2).mean())),
            "ci95_low": float(np.quantile(d, 0.025)), "ci95_high": float(np.quantile(d, 0.975)),
            "p_not_better": float(np.mean(d >= 0))}


def run():
    cfg = load_config()
    seed = set_seed()
    apply_style()
    fig_dir, res_dir, models_dir = get_path("figures_dir"), get_path("results_dir"), get_path("models_dir")
    t = cfg["target"]
    exp1 = pd.read_csv(res_dir / "exp1_results.csv")
    exp2 = pd.read_csv(res_dir / "exp2_results.csv")
    preds = pd.read_csv(res_dir / "test_predictions.csv")
    meta = json.load(open(models_dir / "model_metadata.json"))
    df = load_essays()
    train, test = split_data(df, seed)
    assert (test["essay_id_comp"].values == preds["essay_id_comp"].values).all(), "split mismatch"
    y = test[t].to_numpy()
    summary: dict = {"final_model": meta}

    # ---- 1. exp2 comparison ------------------------------------------------
    exp2["label"] = exp2["config"] + " | " + exp2["model"].map(MODEL_LABELS)
    e2 = exp2.sort_values("cv_rmse_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(e2["label"], e2["cv_rmse_mean"], xerr=e2["cv_rmse_std"], height=0.6,
            color=[BLOCK_COLORS[b] for b in e2["block"]], error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    ax.scatter(e2["test_RMSE"], e2["label"], marker="D", s=22, color="#191919", zorder=3, label="test RMSE")
    for yy, v in enumerate(e2["cv_rmse_mean"]):
        ax.text(v + 0.02, yy, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLOCK_COLORS[b]) for b in "ABC"]
    ax.legend(handles + [ax.collections[-1]], [BLOCK_NAMES[b] for b in "ABC"] + ["test RMSE (reported only)"],
              loc="upper right", fontsize=8)
    ax.set(title="Exp. 2 — model comparison (bars: 5-fold CV RMSE ± sd; lower is better)", xlabel="RMSE")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    save(fig, fig_dir / "eval_01_model_comparison.png")

    # ---- 2. exp1 text representations -------------------------------------
    e1 = exp1.sort_values("cv_rmse_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(e1["config"].str.replace("B:", ""), e1["cv_rmse_mean"], xerr=e1["cv_rmse_std"], height=0.6,
            color=BLOCK_COLORS["B"], error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    for yy, v in enumerate(e1["cv_rmse_mean"]):
        ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set(title="Exp. 1 — text representations (Ridge, 5-fold CV RMSE)", xlabel="RMSE",
           xlim=(0, e1["cv_rmse_mean"].max() * 1.15))
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eval_02_text_representations.png")

    # ---- best per block + NLP contribution ---------------------------------
    best = {b: exp2[exp2.block == b].sort_values("cv_rmse_mean").iloc[0] for b in "ABC"}
    col = {b: f"{r['config']}|{r['model']}" for b, r in best.items()}
    final_col = f"{meta['selected_config']}|{meta['selected_model']}"
    summary["best_per_block"] = {b: {"config": r["config"], "model": r["model"], "cv_rmse": r["cv_rmse_mean"],
                                     **{k[5:]: r[k] for k in r.index if k.startswith("test_")}}
                                 for b, r in best.items()}
    summary["dummy_test"] = regression_report(y, preds["A:tabular|dummy_mean"])
    summary["bootstrap"] = {
        "C_vs_A": bootstrap_diff(y, clip_scores(preds[col["C"]]), clip_scores(preds[col["A"]])),
        "C_vs_B": bootstrap_diff(y, clip_scores(preds[col["C"]]), clip_scores(preds[col["B"]])),
        "B_vs_A": bootstrap_diff(y, clip_scores(preds[col["B"]]), clip_scores(preds[col["A"]])),
    }

    # ---- 3. predicted vs actual (final model) ------------------------------
    p = clip_scores(preds[final_col])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    data = [p[y == s] for s in range(1, 7)]
    bp = axes[0].boxplot(data, positions=range(1, 7), showfliers=False, patch_artist=True, widths=0.55,
                         medianprops={"color": "white", "lw": 2})
    for b in bp["boxes"]:
        b.set(facecolor=SERIES[2], edgecolor=SERIES[2])
    axes[0].plot([0.5, 6.5], [0.5, 6.5], color=NEUTRAL, ls="--", lw=1)
    axes[0].text(5.6, 6.1, "perfect", color=TEXT_2, fontsize=8)
    axes[0].set(title="Predicted vs. true score (test set)", xlabel="True holistic score",
                ylabel="Predicted score", xlim=(0.5, 6.5), ylim=(0.5, 6.5))
    resid = p - y
    axes[1].hist(resid, bins=50, color=SERIES[2])
    axes[1].axvline(0, color=NEUTRAL, lw=1)
    axes[1].set(title="Residuals (predicted − true)", xlabel="Residual", ylabel="Essays")
    fig.tight_layout()
    save(fig, fig_dir / "eval_03_pred_vs_true.png")

    by_score = pd.DataFrame({"y": y, "p": p}).assign(err=lambda d: d.p - d.y).groupby("y")["err"] \
        .agg(n="count", mean_signed_error="mean", MAE=lambda e: e.abs().mean()).round(3)
    by_score.to_csv(res_dir / "error_by_true_score.csv")
    summary["error_by_true_score"] = by_score.to_dict(orient="index")

    # ---- 4. error by prompt ------------------------------------------------
    bp_ = pd.DataFrame({"prompt": test["prompt_name"], "ae": np.abs(resid), "e": resid}) \
        .groupby("prompt").agg(n=("ae", "size"), MAE=("ae", "mean"), bias=("e", "mean")).sort_values("MAE")
    bp_.round(3).to_csv(res_dir / "error_by_prompt.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(bp_.index, bp_["MAE"], color=SERIES[2], height=0.6)
    ax.axvline(np.abs(resid).mean(), color=NEUTRAL, ls="--", lw=1)
    ax.set(title="Final model: MAE by prompt (test set)", xlabel="MAE")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eval_04_error_by_prompt.png")

    # ---- 5. fairness audit -------------------------------------------------
    rows = []
    for g in cfg["features"]["protected"] + ["ell_status", "economically_disadvantaged"]:
        grp = test[g].astype(object).where(test[g].notna(), "Missing")
        for lvl in sorted(grp.unique(), key=str):
            m = (grp == lvl).to_numpy()
            rows.append({"attribute": g, "group": lvl, "n": int(m.sum()), "mean_true": y[m].mean(),
                         "mean_pred": p[m].mean(), "MAE": np.abs(resid[m]).mean(),
                         "mean_signed_error": resid[m].mean()})
    fair = pd.DataFrame(rows).round(3)
    fair.to_csv(res_dir / "fairness_audit.csv", index=False)
    summary["fairness"] = fair.to_dict(orient="records")
    fair_plot = fair[fair.n >= 30]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    lab = fair_plot["attribute"].str.replace("_", " ") + ": " + fair_plot["group"].astype(str)
    ax.barh(lab, fair_plot["mean_signed_error"], height=0.6,
            color=[SERIES[0] if v >= 0 else SERIES[1] for v in fair_plot["mean_signed_error"]])
    ax.axvline(0, color=NEUTRAL, lw=1)
    for yy, (v, n) in enumerate(zip(fair_plot["mean_signed_error"], fair_plot["n"])):
        ax.text(v + (0.005 if v >= 0 else -0.005), yy, f"{v:+.2f} (n={n})", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color=TEXT_2)
    ax.set(title="Fairness audit: mean signed error by group (test set)\n(>0 over-predicts, <0 under-predicts)",
           xlabel="Mean (predicted − true)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    lim = fair_plot["mean_signed_error"].abs().max() * 1.8
    ax.set_xlim(-lim, lim)
    save(fig, fig_dir / "eval_05_fairness.png")

    # ---- 6. permutation importance (final model, raw input columns) --------
    model = joblib.load(models_dir / "final_model.joblib")
    params = model.get_params(deep=True)
    model.set_params(**{k: embedding_cache_path() for k in params if k.endswith("cache_path")})
    cols = input_columns()
    X_te = test[cols]
    sanity = regression_report(y, model.predict(X_te))
    summary["reloaded_model_test"] = sanity
    pi = permutation_importance(model, X_te, y, scoring=clipped_rmse_scorer, n_repeats=5, random_state=seed,
                                n_jobs=1)
    imp = pd.DataFrame({"feature": cols, "rmse_increase_mean": pi.importances_mean,
                        "rmse_increase_std": pi.importances_std}).sort_values("rmse_increase_mean")
    imp.round(4).to_csv(res_dir / "permutation_importance.csv", index=False)
    summary["permutation_importance"] = imp.round(4).to_dict(orient="records")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(imp["feature"], imp["rmse_increase_mean"], xerr=imp["rmse_increase_std"], height=0.55,
            color=[BLOCK_COLORS["B"] if f == cfg["text_column"] else BLOCK_COLORS["A"] for f in imp["feature"]],
            error_kw={"ecolor": TEXT_2})
    for yy, v in enumerate(imp["rmse_increase_mean"]):
        ax.text(v + 0.005, yy, f"+{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set(title="Permutation importance of each input (final model, test set)",
           xlabel="Increase in RMSE when the column is shuffled")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eval_06_permutation_importance.png")

    # ---- 7. interpretable Ridge: n-gram and linguistic coefficients -------
    r = exp1[exp1.config == "B:tfidf+ling"].iloc[0]
    alpha = json.loads(r["best_params"])["alpha"]
    pipe, _ = make_pipeline(False, ("tfidf", "ling"), "ridge", False)
    pipe.set_params(model__alpha=alpha).fit(train[cols], train[t])
    names = pipe.named_steps["features"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_
    is_ling = np.char.startswith(names.astype(str), "ling__")
    terms = pd.Series(coef[~is_ling], index=[n.split("__", 1)[1] for n in names[~is_ling]]).sort_values()
    ling = pd.Series(coef[is_ling], index=[n.split("__", 1)[1] for n in names[is_ling]]).sort_values()
    sel = pd.concat([terms.head(15), terms.tail(15)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].barh(sel.index, sel.values, height=0.6, color=[SERIES[1] if v < 0 else SERIES[0] for v in sel])
    axes[0].set(title="TF-IDF n-grams with largest Ridge weights", xlabel="Coefficient")
    axes[1].barh(ling.index, ling.values, height=0.6, color=[SERIES[1] if v < 0 else SERIES[0] for v in ling])
    axes[1].set(title="Linguistic features (standardised) — Ridge weights", xlabel="Coefficient")
    for ax in axes:
        ax.axvline(0, color=NEUTRAL, lw=1)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save(fig, fig_dir / "eval_07_ridge_coefficients.png")
    summary["ridge_top_positive_terms"] = terms.tail(15)[::-1].round(4).to_dict()
    summary["ridge_top_negative_terms"] = terms.head(15).round(4).to_dict()
    summary["ridge_linguistic_coefs"] = ling.round(4).to_dict()

    # ---- 8. generalisation: CV vs test, prompt hold-out --------------------
    gen = exp2[["config", "model", "cv_train_rmse_mean", "cv_rmse_mean", "test_RMSE"]].copy()
    gen["test_minus_cv"] = gen["test_RMSE"] - gen["cv_rmse_mean"]
    summary["generalisation_gap"] = gen.round(4).to_dict(orient="records")
    pg_path = res_dir / "exp3_prompt_generalization.csv"
    if pg_path.exists():
        pg = pd.read_csv(pg_path)
        agg = pg.groupby("candidate")["rmse"].agg(["mean", "std"])
        rand_cv = {f"{r['config']}|{r['model']}": r["cv_rmse_mean"] for _, r in exp2.iterrows()}
        agg["random_cv_rmse"] = [rand_cv[c] for c in agg.index]
        summary["prompt_holdout"] = agg.round(4).to_dict(orient="index")
        fig, ax = plt.subplots(figsize=(8, 3.2))
        yy = np.arange(len(agg))
        ax.barh(yy - 0.18, agg["random_cv_rmse"], height=0.34, color=SERIES[0], label="random 5-fold CV")
        ax.barh(yy + 0.18, agg["mean"], height=0.34, color=SERIES[1], label="unseen prompts (GroupKFold)")
        ax.set_yticks(yy, agg.index, fontsize=8)
        ax.legend(fontsize=8, loc="lower right")
        ax.set(title="Exp. 3 — generalisation to unseen prompts", xlabel="RMSE")
        ax.grid(axis="y", visible=False)
        save(fig, fig_dir / "eval_08_prompt_generalisation.png")

    # ---- 9. largest errors (ids + metadata only) ---------------------------
    errs = test[["essay_id_comp", "prompt_name", "grade_level", "word_count"]].assign(
        true=y, pred=p.round(2), error=resid.round(2)).reindex(np.argsort(-np.abs(resid))).head(20)
    errs.to_csv(res_dir / "largest_errors.csv", index=False)

    json.dump(summary, open(res_dir / "evaluation_summary.json", "w"), indent=2, default=float)
    print(json.dumps({"best_per_block": summary["best_per_block"], "bootstrap": summary["bootstrap"],
                      "reloaded_model_test": sanity}, indent=2, default=float))


if __name__ == "__main__":
    run()

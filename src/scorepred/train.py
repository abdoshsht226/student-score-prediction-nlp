"""Run all experiments, select the final model by cross-validation, save it.

Usage:
    python -m scorepred.train                 # full run (all experiments)
    python -m scorepred.train --exp exp2      # a subset
    python -m scorepred.train --sample 2000   # quick smoke run on a subsample

Protocol
--------
1. One stratified 80/20 train/test split (seed 42). The test set is locked
   away: it is never used for preprocessing, tuning or model selection.
2. Every candidate = Pipeline(features -> model). Hyper-parameters are tuned
   with GridSearchCV (5-fold stratified CV on the training set only).
3. The final model is the candidate with the lowest mean CV RMSE in exp2.
4. Test-set metrics are computed for all candidates *after* the fact and are
   reported for transparency only.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from scorepred import __version__
from scorepred.config import get_path, load_config, set_seed
from scorepred.data.load import load_essays
from scorepred.features import build_preprocessor, input_columns, strip_cache_paths
from scorepred.metrics import clipped_rmse_scorer, regression_report
from scorepred.models import MODEL_NAMES, model_space

TAB_DENSE_TEXT = ("embed", "ling")  # text block usable by every model family

# (experiment, config label, use tabular?, text representations, model, dense?)
EXP1 = [("exp1", f"B:{'+'.join(t)}", False, t, "ridge", False) for t in
        [("bow",), ("tfidf",), ("tfidf_lemma",), ("ling",), ("embed",), ("tfidf", "ling"), ("embed", "ling")]]
EXP2 = (
    [("exp2", "A:tabular", True, (), m, True) for m in MODEL_NAMES]
    + [("exp2", "B:embed+ling", False, TAB_DENSE_TEXT, m, True) for m in MODEL_NAMES]
    + [("exp2", "C:tabular+embed+ling", True, TAB_DENSE_TEXT, m, True) for m in MODEL_NAMES]
    + [("exp2", "B:tfidf+ling", False, ("tfidf", "ling"), "ridge", False),
       ("exp2", "C:tabular+tfidf+ling", True, ("tfidf", "ling"), "ridge", False),
       ("exp2", "C:tabular+tfidf+embed+ling", True, ("tfidf", "embed", "ling"), "ridge", False)]
)


def split_data(df: pd.DataFrame, seed: int):
    cfg = load_config()
    y = df[cfg["target"]]
    train, test = train_test_split(df, test_size=cfg["split"]["test_size"], random_state=seed,
                                   stratify=y if cfg["split"]["stratify"] else None)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def make_pipeline(tabular: bool, text, model_name: str, dense: bool, memory=None):
    est, grid = model_space(model_name)
    pipe = Pipeline([("features", build_preprocessor(tabular, text, dense=dense)), ("model", est)],
                    memory=memory)
    return pipe, grid


def _checkpoint_path(spec, n_train: int) -> Path:
    exp, label, _, _, model_name, _ = spec
    safe = re.sub(r"[^A-Za-z0-9]+", "_", f"{exp}_{label}_{model_name}_{n_train}")
    return get_path("cache_dir") / "checkpoints" / f"{safe}.joblib"


def run_candidate(spec, X_tr, y_tr, X_te, y_te, cv, memory, n_jobs, resume=True):
    """Tune one candidate with GridSearchCV. Finished candidates are checkpointed
    so an interrupted run (e.g. out of memory) can resume without refitting."""
    ckpt = _checkpoint_path(spec, len(X_tr))
    if resume and ckpt.exists():
        row, est, pred = joblib.load(ckpt)
        print(f"  {spec[1]:<32} {spec[4]:<24} (resumed from checkpoint) CV RMSE {row['cv_rmse_mean']:.4f}",
              flush=True)
        return row, est, pred
    exp, label, tab, text, model_name, dense = spec
    pipe, grid = make_pipeline(tab, text, model_name, dense, memory)
    t0 = time.time()
    search = GridSearchCV(pipe, grid, cv=cv, scoring=clipped_rmse_scorer, n_jobs=n_jobs,
                          refit=True, return_train_score=True, error_score="raise")
    search.fit(X_tr, y_tr)
    secs = time.time() - t0
    i = search.best_index_
    row = {
        "experiment": exp, "config": label, "block": label.split(":")[0], "model": model_name,
        "cv_rmse_mean": -search.cv_results_["mean_test_score"][i],
        "cv_rmse_std": search.cv_results_["std_test_score"][i],
        "cv_train_rmse_mean": -search.cv_results_["mean_train_score"][i],
        "best_params": json.dumps({k.replace("model__", ""): v for k, v in search.best_params_.items()}),
        "fit_seconds": round(secs, 1),
    }
    pred = search.predict(X_te)
    row.update({f"test_{k}": v for k, v in regression_report(y_te, pred).items()})
    print(f"  {label:<32} {model_name:<24} CV RMSE {row['cv_rmse_mean']:.4f}+/-{row['cv_rmse_std']:.4f} "
          f"| test RMSE {row['test_RMSE']:.4f} R2 {row['test_R2']:.3f} ({secs:.0f}s)", flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((row, search.best_estimator_, pred), ckpt)
    return row, search.best_estimator_, pred


def prompt_generalization(estimators: dict, X, y, groups, n_jobs) -> pd.DataFrame:
    """Leave-prompts-out CV: can the model score essays on *unseen* prompts?"""
    rows = []
    gkf = GroupKFold(n_splits=5)
    for name, est in estimators.items():
        res = cross_validate(clone(est), X, y, groups=groups, cv=gkf, scoring=clipped_rmse_scorer,
                             n_jobs=n_jobs)
        for fold, s in enumerate(res["test_score"]):
            rows.append({"candidate": name, "fold": fold, "rmse": -s})
        print(f"  prompt-holdout {name:<45} RMSE {-res['test_score'].mean():.4f}", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp1,exp2,exp3")
    ap.add_argument("--sample", type=int, default=0, help="subsample N essays (smoke test)")
    ap.add_argument("--n-jobs", type=int, default=6,
                    help="parallel CV workers (each holds a copy of the features; 6 fits in 16 GB RAM)")
    ap.add_argument("--fresh", action="store_true", help="ignore checkpoints of finished candidates")
    args = ap.parse_args(argv)
    exps = set(args.exp.split(","))

    cfg = load_config()
    seed = set_seed()
    results_dir, models_dir = get_path("results_dir"), get_path("models_dir")
    memory = str(get_path("cache_dir") / "joblib")

    df = load_essays()
    if args.sample:
        df = df.sample(n=args.sample, random_state=seed).reset_index(drop=True)
    train, test = split_data(df, seed)
    cols, target = input_columns(), cfg["target"]
    X_tr, y_tr, X_te, y_te = train[cols], train[target].to_numpy(), test[cols], test[target].to_numpy()
    print(f"[train] train={len(train)} test={len(test)} features={cols}")
    if not args.sample:
        json.dump({"seed": seed, "train_ids": train["essay_id_comp"].tolist(),
                   "test_ids": test["essay_id_comp"].tolist()},
                  open(results_dir / "split.json", "w"))

    cv = StratifiedKFold(n_splits=cfg["cv"]["folds"], shuffle=True, random_state=seed)
    preds = pd.DataFrame({"essay_id_comp": test["essay_id_comp"], "y_true": y_te})
    best = {}

    for exp_name, specs in (("exp1", EXP1), ("exp2", EXP2)):
        if exp_name not in exps:
            continue
        print(f"[train] === {exp_name} ===")
        rows = []
        for spec in specs:
            row, est, pred = run_candidate(spec, X_tr, y_tr, X_te, y_te, cv, memory, args.n_jobs,
                                          resume=not args.fresh and not args.sample)
            rows.append(row)
            preds[f"{spec[1]}|{spec[4]}"] = pred
            best[(exp_name, spec[1], spec[4])] = (row, est)
        out = pd.DataFrame(rows)
        if not args.sample:
            out.to_csv(results_dir / f"{exp_name}_results.csv", index=False)

    if "exp2" in exps:
        exp2 = {k: v for k, v in best.items() if k[0] == "exp2"}
        sel_key = min(exp2, key=lambda k: exp2[k][0]["cv_rmse_mean"])
        sel_row, final = exp2[sel_key]
        print(f"[train] selected by CV: {sel_key[1]} / {sel_key[2]}  CV RMSE {sel_row['cv_rmse_mean']:.4f}")
        if "exp3" in exps:
            print("[train] === exp3: prompt generalisation ===")
            def best_of(block):
                ks = [k for k in exp2 if k[1].startswith(block)]
                return min(ks, key=lambda k: exp2[k][0]["cv_rmse_mean"])
            cands = {}
            for block in ("A:", "B:", "C:"):
                k = best_of(block)
                cands[f"{k[1]}|{k[2]}"] = exp2[k][1]
            ests = {n: clone(e).set_params(memory=memory) for n, e in cands.items()}
            pg = prompt_generalization(ests, X_tr, y_tr, train["prompt_name"], args.n_jobs)
            if not args.sample:
                pg.to_csv(results_dir / "exp3_prompt_generalization.csv", index=False)

        if not args.sample:
            preds.to_csv(results_dir / "test_predictions.csv", index=False)
            strip_cache_paths(final)
            final.set_params(memory=None)
            joblib.dump(final, models_dir / "final_model.joblib", compress=3)
            meta = {
                "selected_config": sel_key[1], "selected_model": sel_key[2],
                "best_params": json.loads(sel_row["best_params"]),
                "cv_rmse_mean": sel_row["cv_rmse_mean"], "cv_rmse_std": sel_row["cv_rmse_std"],
                "test_metrics": {k[5:]: v for k, v in sel_row.items() if k.startswith("test_")},
                "input_columns": cols, "target": target, "score_range": cfg["score_range"],
                "n_train": len(train), "n_test": len(test), "seed": seed,
                "embedding_model": cfg["text"]["embeddings"]["model_name"],
                "package_version": __version__, "sklearn_version": sklearn.__version__,
                "python_version": platform.python_version(),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            json.dump(meta, open(models_dir / "model_metadata.json", "w"), indent=2)
            json.dump(meta, open(results_dir / "final_model.json", "w"), indent=2)
            print(f"[train] saved final model -> {models_dir / 'final_model.joblib'}")


if __name__ == "__main__":
    main()

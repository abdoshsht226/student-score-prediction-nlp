"""Exploratory data analysis: figures + a machine-readable summary.

EDA statistics that could influence modelling decisions are computed on the
*training split only*, so that nothing about the held-out test essays leaks
into design choices. Dataset-level descriptives (size, missingness) are
reported for the full corpus.

Usage: python -m scorepred.eda
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer

from scorepred.config import get_path, load_config, set_seed
from scorepred.data.load import load_essays
from scorepred.nlp.linguistic_features import FEATURE_NAMES, LinguisticFeatures
from scorepred.nlp.text_cleaning import LemmaTokenizer, normalize_text
from scorepred.plotting import BLOCK_COLORS, DIV, GRID, NEUTRAL, SEQ, SERIES, TEXT_2, apply_style, plt, save
from scorepred.train import split_data


def run():
    cfg = load_config()
    seed = set_seed()
    apply_style()
    fig_dir = get_path("figures_dir")
    df = load_essays()
    train, _ = split_data(df, seed)
    t = cfg["target"]
    summary: dict = {"n_essays": len(df), "n_train": len(train)}

    # 1. target distribution ---------------------------------------------
    counts = train[t].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(counts.index, counts.values, color=SERIES[0], width=0.7)
    for x, v in zip(counts.index, counts.values):
        ax.text(x, v, f"{v / counts.sum():.0%}", ha="center", va="bottom", color=TEXT_2, fontsize=9)
    ax.set(title="Holistic essay score distribution (training set)", xlabel="Score (1-6)", ylabel="Essays")
    ax.grid(axis="x", visible=False)
    save(fig, fig_dir / "eda_01_target_distribution.png")
    summary["target"] = {"mean": float(train[t].mean()), "std": float(train[t].std()),
                         "proportions": (counts / counts.sum()).round(4).to_dict()}

    # 2. missing values ------------------------------------------------------
    miss = df.drop(columns=["essay_id_comp"]).isna().mean().sort_values()
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(miss.index, miss.values * 100, color=SERIES[0], height=0.55)
    for y, v in enumerate(miss.values):
        ax.text(v * 100 + 0.4, y, f"{v:.1%}", va="center", color=TEXT_2, fontsize=9)
    ax.set(title="Missing values by column (full corpus)", xlabel="% of essays missing")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eda_02_missing_values.png")
    summary["missing_fraction"] = miss.round(4).to_dict()

    # 3. categorical context vs score --------------------------------------
    cat_cols = ["grade_level", "task", "ell_status", "economically_disadvantaged"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    summary["score_by_group"] = {}
    for ax, c in zip(axes.ravel(), cat_cols):
        g = train.assign(**{c: train[c].astype(object).where(train[c].notna(), "Missing")}) \
                 .groupby(c)[t].agg(["mean", "count", "sem"])
        g.index = g.index.map(lambda v: str(int(v)) if isinstance(v, float) else str(v))
        ax.barh(g.index, g["mean"], xerr=1.96 * g["sem"], color=SERIES[0], height=0.55,
                error_kw={"ecolor": TEXT_2, "elinewidth": 1})
        for y, (m, n) in enumerate(zip(g["mean"], g["count"])):
            ax.text(0.05, y, f"n={n}", va="center", color="white", fontsize=8)
        ax.set(title=c.replace("_", " "), xlim=(0, 5.2), xlabel="Mean score (95% CI)")
        ax.grid(axis="y", visible=False)
        summary["score_by_group"][c] = g[["mean", "count"]].round(3).to_dict(orient="index")
    fig.suptitle("Student/assignment context vs. mean essay score (training set)", fontweight="bold")
    fig.tight_layout()
    save(fig, fig_dir / "eda_03_context_vs_score.png")

    g = train.groupby("prompt_name")[t].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(g.index, g["mean"], color=SERIES[0], height=0.6)
    ax.axvline(train[t].mean(), color=NEUTRAL, lw=1, ls="--")
    ax.text(train[t].mean(), len(g) - 0.4, " overall mean", color=TEXT_2, fontsize=8)
    ax.set(title="Mean score by writing prompt (training set)", xlabel="Mean holistic score")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eda_04_score_by_prompt.png")
    summary["score_by_prompt"] = g.round(3).to_dict(orient="index")

    # 4. text length ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(train["word_count"], bins=60, color=SERIES[0])
    axes[0].set(title="Essay length distribution", xlabel="Words per essay", ylabel="Essays")
    data = [train.loc[train[t] == s, "word_count"] for s in range(1, 7)]
    bp = axes[1].boxplot(data, tick_labels=list(range(1, 7)), showfliers=False, patch_artist=True,
                         medianprops={"color": "white", "lw": 2})
    for b in bp["boxes"]:
        b.set(facecolor=SERIES[0], edgecolor=SERIES[0])
    axes[1].set(title="Essay length by score", xlabel="Holistic score", ylabel="Words (outliers hidden)")
    fig.tight_layout()
    save(fig, fig_dir / "eda_05_text_length.png")
    rho, p = stats.spearmanr(train["word_count"], train[t])
    summary["length"] = {"median_words": float(train["word_count"].median()),
                         "max_words": int(train["word_count"].max()),
                         "spearman_words_score": float(rho), "p_value": float(p)}

    # 5. linguistic features: correlation heatmap ---------------------------
    feats = pd.DataFrame(LinguisticFeatures().transform(train["full_text"]), columns=FEATURE_NAMES)
    feats["grade_level"] = train["grade_level"].values
    feats["score"] = train[t].values
    corr = feats.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else TEXT_2)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Spearman ρ")
    ax.set_title("Spearman correlations: linguistic features, grade and score (training set)")
    save(fig, fig_dir / "eda_06_correlation_heatmap.png")
    summary["spearman_with_score"] = corr["score"].drop("score").round(3).sort_values().to_dict()

    # 6. feature distributions by score band --------------------------------
    band = pd.cut(feats["score"], [0, 2, 4, 6], labels=["low (1-2)", "mid (3-4)", "high (5-6)"])
    show = ["mean_word_len", "guiraud_index", "mean_sentence_len", "n_paragraphs",
            "pct_sentences_capitalised", "lowercase_i_rate"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, f in zip(axes.ravel(), show):
        lo, hi = feats[f].quantile([0.01, 0.99])
        bins = np.linspace(lo, hi, 40)
        for k, (lab, col) in enumerate(zip(band.cat.categories, SERIES[:3])):
            ax.hist(feats.loc[band == lab, f].clip(lo, hi), bins=bins, density=True, histtype="step",
                    lw=2, color=col, label=lab)
        ax.set(title=f, yticks=[])
    axes[0, 0].legend(title="score band", fontsize=8)
    fig.suptitle("Linguistic feature distributions by score band (training set)", fontweight="bold")
    fig.tight_layout()
    save(fig, fig_dir / "eda_07_feature_distributions.png")

    # 7. vocabulary: most frequent terms and most score-discriminative ------
    tok = LemmaTokenizer(remove_stopwords=True)
    cv = CountVectorizer(preprocessor=normalize_text, tokenizer=tok, token_pattern=None, lowercase=False,
                         min_df=20)
    X = cv.fit_transform(train["full_text"])
    vocab = np.array(cv.get_feature_names_out())
    freq = np.asarray(X.sum(0)).ravel()
    top = np.argsort(-freq)[:25]
    hi_mask = train[t].values >= 5
    lo_mask = train[t].values <= 2
    Xb = (X > 0).astype(float)
    p_hi = (np.asarray(Xb[hi_mask].sum(0)).ravel() + 1) / (hi_mask.sum() + 2)
    p_lo = (np.asarray(Xb[lo_mask].sum(0)).ravel() + 1) / (lo_mask.sum() + 2)
    log_odds = np.log(p_hi / (1 - p_hi)) - np.log(p_lo / (1 - p_lo))
    order = np.argsort(log_odds)
    lo_terms, hi_terms = order[:15], order[-15:]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].barh(vocab[top][::-1], freq[top][::-1], color=SERIES[0], height=0.6)
    axes[0].set(title="25 most frequent lemmas (stop words removed)", xlabel="Occurrences")
    terms = np.r_[lo_terms, hi_terms]
    axes[1].barh(vocab[terms], log_odds[terms], height=0.6,
                 color=[BLOCK_COLORS["B"] if v < 0 else BLOCK_COLORS["A"] for v in log_odds[terms]])
    axes[1].axvline(0, color=NEUTRAL, lw=1)
    axes[1].set(title="Lemmas most associated with high (5-6) vs low (1-2) scores",
                xlabel="log-odds ratio of appearing (high vs low)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save(fig, fig_dir / "eda_08_vocabulary.png")
    summary["top_terms"] = vocab[top].tolist()
    summary["high_score_terms"] = vocab[hi_terms][::-1].tolist()
    summary["low_score_terms"] = vocab[lo_terms].tolist()
    summary["vocab_size_min_df20"] = int(len(vocab))

    out = get_path("results_dir") / "eda_summary.json"
    json.dump(summary, open(out, "w"), indent=2, default=str)
    print(f"[eda] figures -> {fig_dir}; summary -> {out}")
    return summary


if __name__ == "__main__":
    run()

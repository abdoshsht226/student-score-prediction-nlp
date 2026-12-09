"""Generate the two analysis notebooks (then execute them with nbconvert).

Notebooks are thin: they call the package modules and display results so
that the logic lives in tested Python code, not in notebook cells.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.max_colwidth', 80)
FIG = ROOT / 'reports' / 'figures'; RES = ROOT / 'reports' / 'results'"""


def eda():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 01 – Data exploration (PERSUADE 2.0)\n\nThis notebook reproduces the exploratory analysis. "
           "Figures are produced by `scorepred.eda` (run `python -m scorepred.eda`); statistics that could "
           "influence modelling are computed on the **training split only**."),
        code(SETUP),
        md("## 1. Load and clean\nThe raw CSV has one row per discourse element; `clean_essays` aggregates "
           "to essays and logs every cleaning step."),
        code("from scorepred.data.load import load_raw, clean_essays\nrep = {}\n"
             "essays = clean_essays(load_raw(), rep)\nrep"),
        code("# protected attributes are not displayed row-by-row\n"
             "essays[['essay_id_comp', 'holistic_essay_score', 'task', 'prompt_name', 'grade_level', "
             "'ell_status', 'economically_disadvantaged', 'word_count']].head()"),
        code("essays[['holistic_essay_score', 'grade_level', 'word_count']].describe().round(2)"),
        md("## 2. Target distribution"),
        code("display(Image(FIG / 'eda_01_target_distribution.png'))"),
        md("**Interpretation.** Scores are unimodal and concentrated on 3–4 (≈59 % of essays); the extremes "
           "1 and 6 are rare (≈4 % each). A model minimising squared error will therefore tend to pull "
           "predictions toward the middle (*regression to the mean*); we check this in the error analysis. "
           "The imbalance also motivates a **stratified** split."),
        md("## 3. Missing values"),
        code("display(Image(FIG / 'eda_02_missing_values.png'))"),
        md("**Interpretation.** Only context variables are missing: economic status and disability (~23 %), "
           "ELL (5 %) and grade (4.5 %). Text and target are complete. Missingness is *not random* — e.g. all "
           "Georgia Virtual essays lack a grade — so we impute **and** add a missing-indicator/category rather "
           "than dropping rows."),
        md("## 4. Student context vs. score"),
        code("display(Image(FIG / 'eda_03_context_vs_score.png'))\ndisplay(Image(FIG / 'eda_04_score_by_prompt.png'))"),
        md("**Interpretation.** Context variables carry real signal: independent-task essays average ≈0.8 points "
           "higher than text-dependent ones; ELL students and economically disadvantaged students score lower on "
           "average; and prompt means range from 2.4 to 4.5. Grade is **not monotonic** (grade 11 ≈ 4.7 but grade "
           "10 ≈ 3.1) because grade is confounded with prompt and provider (state). These are *associations*, "
           "not causes — e.g. ELL status reflects language exposure and structural factors."),
        md("## 5. Text length"),
        code("display(Image(FIG / 'eda_05_text_length.png'))\njson.load(open(RES / 'eda_summary.json'))['length']"),
        md("**Interpretation.** Length is the single strongest correlate of score (Spearman ρ ≈ 0.77). "
           "Longer essays usually contain more developed arguments, but length is also a known *shortcut* in "
           "automated essay scoring that a student could game. We keep it as a feature (it is legitimately "
           "informative) but discuss it as a limitation."),
        md("## 6. Linguistic features"),
        code("display(Image(FIG / 'eda_06_correlation_heatmap.png'))\n"
             "pd.Series(json.load(open(RES / 'eda_summary.json'))['spearman_with_score'])"),
        md("**Interpretation.** Length-related features (characters, words, sentences) are highly inter-correlated "
           "(multicollinearity → favours regularised models such as Ridge). The raw type-token ratio correlates "
           "*negatively* with score (ρ ≈ −0.56) purely because TTR falls as texts get longer; Guiraud's "
           "length-corrected index correlates *positively* (ρ ≈ +0.38). Mechanics matter too: a higher rate of "
           "lower-case \"i\" goes with lower scores, and capitalised sentence starts, longer words and more "
           "commas go with higher scores."),
        code("display(Image(FIG / 'eda_07_feature_distributions.png'))"),
        md("## 7. Vocabulary"),
        code("display(Image(FIG / 'eda_08_vocabulary.png'))"),
        md("**Interpretation.** The most frequent lemmas reflect the prompts (*student, school, car, vote*). The "
           "high-score lemmas are academic connectives and abstract vocabulary (*effectively, additionally, "
           "detrimental*), whereas the \"low-score\" lemmas are almost all specific to the *\"A Cowboy Who Rode "
           "the Waves\"* prompt (*cowboy, cattle, Luke*), which was written by grade-6 students and has the lowest "
           "mean score. This is a **confound**: vocabulary can encode *which prompt* was answered rather than "
           "writing quality. It motivates Experiment 3 (generalisation to unseen prompts)."),
    ]
    return nb


def results():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 02 – Experiments and results\n\nAll numbers below are read from the machine-readable files "
           "written by `python -m scorepred.train` and `python -m scorepred.evaluate`. Nothing is typed by hand."),
        code(SETUP),
        md("## Experiment 1 – text representations (Ridge, text only)"),
        code("e1 = pd.read_csv(RES / 'exp1_results.csv')\n"
             "e1[['config','cv_rmse_mean','cv_rmse_std','test_MAE','test_RMSE','test_R2','best_params']]"
             ".sort_values('cv_rmse_mean').round(4)"),
        code("display(Image(FIG / 'eval_02_text_representations.png'))"),
        md("## Experiment 2 – tabular vs. text vs. combined"),
        code("e2 = pd.read_csv(RES / 'exp2_results.csv')\n"
             "e2[['config','model','cv_rmse_mean','cv_rmse_std','cv_train_rmse_mean','test_MAE','test_MSE',"
             "'test_RMSE','test_R2','test_QWK']].sort_values('cv_rmse_mean').round(4)"),
        code("display(Image(FIG / 'eval_01_model_comparison.png'))"),
        md("## Does NLP improve prediction? (paired bootstrap, test set)"),
        code("ev = json.load(open(RES / 'evaluation_summary.json'))\n"
             "pd.DataFrame(ev['best_per_block']).T[['config','model','cv_rmse','MAE','RMSE','R2','QWK']]"),
        code("pd.DataFrame(ev['bootstrap']).T.round(4)"),
        md("## Final model"),
        code("json.load(open(RES / 'final_model.json'))"),
        code("display(Image(FIG / 'eval_03_pred_vs_true.png'))\npd.read_csv(RES / 'error_by_true_score.csv')"),
        md("## Feature contributions"),
        code("display(Image(FIG / 'eval_06_permutation_importance.png'))\n"
             "display(Image(FIG / 'eval_07_ridge_coefficients.png'))"),
        md("## Errors by prompt and fairness audit"),
        code("display(Image(FIG / 'eval_04_error_by_prompt.png'))\ndisplay(Image(FIG / 'eval_05_fairness.png'))\n"
             "pd.read_csv(RES / 'fairness_audit.csv')"),
        md("## Experiment 3 – generalisation to unseen prompts"),
        code("display(Image(FIG / 'eval_08_prompt_generalisation.png'))\npd.DataFrame(ev['prompt_holdout']).T"),
        md("## Largest errors (ids and metadata only)"),
        code("pd.read_csv(RES / 'largest_errors.csv')"),
        md("See `PROJECT_REPORT.md` for the written discussion of these results."),
    ]
    return nb


if __name__ == "__main__":
    for name, nb in [("01_data_exploration.ipynb", eda()), ("02_experiments_and_results.ipynb", results())]:
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, ROOT / "notebooks" / name)
        print("wrote", name)

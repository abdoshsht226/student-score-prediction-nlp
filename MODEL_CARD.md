# Model Card — Essay Score Predictor (PERSUADE 2.0)

Following the structure of Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
| | |
|---|---|
| **Name** | `final_model.joblib` (scorepred 1.0.0) |
| **Type** | scikit-learn `Pipeline`: `ColumnTransformer` → `Ridge` regression (α = 3) |
| **Inputs** | essay text; grade level; task; prompt; ELL status; economic-disadvantage status |
| **Features** | one-hot/scaled context (≈27) · TF-IDF word 1–2-grams (50,000) · MiniLM sentence embeddings (384, `sentence-transformers/all-MiniLM-L6-v2`, frozen) · 15 linguistic features (winsorised + standardised) |
| **Output** | continuous holistic score clipped to [1, 6]; rounded rubric level for display |
| **Training data** | 12,474 essays (80 % stratified split of 15,593 PERSUADE 2.0 essays, seed 42) |
| **Selection** | lowest 5-fold CV RMSE among the 18 Experiment-2 candidates |
| **Size** | ≈ 1 MB (the MiniLM encoder, ≈ 90 MB, is downloaded from Hugging Face on first use) |
| **Hardware** | trains on CPU; embeddings use an NVIDIA GPU automatically if available |
| **Library versions** | scikit-learn 1.9.1, Python 3.12 (pickle must be loaded with the same scikit-learn) |
| **Licence** | code MIT; trained on CC BY 4.0 data |

## Intended use
* **Primary:** educational research and teaching, a demonstration of how NLP features predict
  holistic writing quality, and formative, low-stakes feedback *alongside* a teacher.
* **Users:** students, instructors and researchers in NLP / learning analytics.
* **Out of scope:** grading, admission, placement, or any high-stakes decision about an
  individual; non-English text; genres other than argumentative essays; inferring ability from
  demographics.

## Evaluation data and metrics
Held-out test set of 3,119 essays (never used for training, tuning or selection).

| Metric | Value |
|---|---|
| MAE | 0.436 |
| MSE | 0.308 |
| RMSE | 0.555 |
| R² | 0.773 |
| Quadratic weighted kappa | 0.846 |
| Exact agreement (rounded) | 64.9 % |
| Within ±1 point | 98.9 % |
| 5-fold CV RMSE (training set) | 0.560 ± 0.007 |
| RMSE on unseen prompts (GroupKFold) | 0.645 ± 0.085 |

Baselines on the same test set: mean predictor RMSE 1.163; best context-only model 0.950;
best text-only model 0.565.

## Factors and disaggregated performance
Errors grow at the extremes of the scale (true 1: MAE 0.75, over-predicted; true 6: MAE 0.63,
under-predicted). By group (attributes not used by the model except ELL/economic):

| Group | n | MAE | Mean signed error |
|---|---|---|---|
| Female / Male | 1560 / 1559 | 0.437 / 0.435 | +0.01 / +0.02 |
| ELL yes / no | 268 / 2692 | 0.479 / 0.434 | +0.07 / +0.01 |
| Econ. disadvantaged / not | 1072 / 1337 | 0.441 / 0.421 | +0.03 / +0.01 |
| Disability yes / no | 310 / 2107 | 0.454 / 0.427 | +0.04 / +0.02 |
| Race/ethnicity (6 groups) | 13–1401 | 0.38–0.44 | −0.00 to +0.10 |

Full table: `reports/results/fairness_audit.csv`.

## Ethical considerations
* Gender, race/ethnicity and disability are excluded from the inputs. ELL and economic status
  are included as educational context, but their contribution is negligible
  (permutation importance ≤ 0.006 RMSE).
* Associations are correlational. Lower average scores for some groups reflect structural
  factors, not individual capacity.
* Length and vocabulary shortcuts could be gamed; predictions should never be shown to students
  as an "official" score.
* Data are de-identified by the corpus authors; no essay text is redistributed in this repository.

## Caveats and recommendations
* Expect larger errors for prompts, grade levels or populations not represented in PERSUADE 2.0.
* Report the prediction with its uncertainty (≈ ± 0.55 points) and the rubric description.
* Keep a human in the loop. Re-validate before any new deployment context.
* Re-train if scikit-learn is upgraded (pickles are version-specific).

## Related research model (not deployed)
Experiment 4 fine-tuned **DeBERTa-v3-small** end-to-end on an RTX 3050 GPU (145 min). On the same
test set it reaches MAE 0.415, RMSE 0.524, R² 0.797, QWK 0.862; blended 0.75/0.25 with this Ridge
model, RMSE 0.515 and R² 0.804. It is not the deployed model: 565 MB of weights (not in the
repository), practical only with a GPU, and harder to explain. It was evaluated with one seed
and one validation fold, and its prompt-holdout and fairness behaviour were not audited. See
[PROJECT_REPORT.md §5.9](PROJECT_REPORT.md#59-experiment-4--fine-tuning-a-transformer-on-the-gpu).

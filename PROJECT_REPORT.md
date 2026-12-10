# Student Academic Performance Prediction Using Natural Language Processing and Machine Learning

**Project report** · University NLP course project · December 2026

---

## Abstract

We predict students' holistic writing scores (1–6) from their essays and from contextual
student information, using the PERSUADE 2.0 corpus of 15,593 argumentative essays written by
U.S. students in grades 6–12. We compare five text representations (Bag of Words, TF-IDF,
lemmatised TF-IDF, hand-crafted linguistic features and pretrained MiniLM sentence embeddings)
and five regression model families across three feature configurations: tabular context only,
text only, and combined. All preprocessing lives in scikit-learn pipelines fitted on training
folds only; models are selected by 5-fold cross-validation and evaluated once on a held-out test
set of 3,119 essays. Text features dominate: the best text-only model (Ridge on TF-IDF + linguistic features) reaches a test RMSE of 0.565 (R² 0.764) versus 0.950 (R² 0.333) for the best tabular-only model and 1.163 for the mean baseline. Adding student context to text gives a small but statistically reliable improvement (ΔRMSE −0.010, 95 % bootstrap CI [−0.014, −0.005]). The final model, Ridge regression on tabular + TF-IDF + MiniLM + linguistic features selected by cross-validation, achieves test MAE 0.436, RMSE 0.555, R² 0.773 and quadratic weighted kappa 0.846. Error rises by about 15 % on prompts unseen in training, extreme scores are pulled toward the mean, and errors are similar across demographic groups. In an additional experiment, fine-tuning DeBERTa-v3-small end-to-end on a laptop GPU lowers test RMSE to 0.524 (R² 0.797, QWK 0.862), and a blend of the transformer with the Ridge model reaches 0.515 (R² 0.804); both gains over Ridge are statistically reliable.

## 1. Introduction

### 1.1 Problem statement
Writing is a core academic skill, but scoring essays is slow, costly and subject to rater
variability. Automated essay scoring (AES) has been studied since Page (1966) and is used
operationally (e.g. e-rater; Attali & Burstein, 2006). In learning analytics, by contrast,
student-performance prediction is usually done from *tabular* records (demographics,
attendance, prior grades; e.g. Cortez & Silva, 2008) and rarely uses the text that students
actually produce.

This project asks: **given a student's essay and the information known about the student
before grading, how accurately can we predict the score a trained rater would give, and how
much of that accuracy comes from NLP features of the text?**

### 1.2 Objectives
1. Build a reproducible pipeline that accepts numerical, categorical and textual student data.
2. Apply and *compare* justified NLP preprocessing and representation techniques.
3. Train, tune and compare baseline, linear, tree-ensemble and NLP-based regression models.
4. Quantify the contribution of text beyond tabular features (configurations A/B/C).
5. Evaluate with MAE, MSE, RMSE and R² (plus QWK), analyse errors, generalisation and fairness.
6. Deliver an interactive Streamlit application that uses the exact training pipeline.

### 1.3 Research motivation and hypotheses
* **H1:** Text-derived features predict writing scores far better than contextual student
  features alone, because the score is a judgement of the text itself.
* **H2:** Combining context with text yields a *small but real* improvement over text alone,
  because context (grade, task type, prompt, language background) shifts rater expectations and
  score distributions in ways not fully visible in the text.
* **H3:** Representations that keep surface/stylistic information (TF-IDF with function words,
  linguistic features) beat aggressive normalisation (stop-word removal + lemmatisation), since
  raters assess mechanics and style.

These are hypotheses stated *before* running the experiments; Section 6 reports whether the data
support them.

## 2. Related work (brief)
* **Feature-based AES.** Early systems such as Project Essay Grade (Page, 1966) and e-rater
  (Attali & Burstein, 2006) regress scores on interpretable features: length, vocabulary,
  grammar/mechanics, organisation. Our linguistic features follow this tradition.
* **Vector-space text models.** TF-IDF term weighting (Salton & Buckley, 1988) with linear
  models remains a strong baseline for document-level regression.
* **Neural AES.** Neural networks (Taghipour & Ng, 2016) and, more recently, fine-tuned
  transformers achieve the best agreement with raters but require GPUs and large compute.
  Sentence-BERT (Reimers & Gurevych, 2019) and distilled encoders such as MiniLM
  (Wang et al., 2020) provide cheap, general-purpose embeddings without fine-tuning.
* **Tabular student-performance prediction.** Classic work uses demographics and school records
  (Cortez & Silva, 2008; Kuzilek et al., 2017) with tree ensembles (Breiman, 2001;
  Friedman, 2001).
* **The corpus.** PERSUADE 2.0 (Crossley et al., 2024) adds holistic scores and student
  demographics to the PERSUADE essays, enabling the text-vs-context comparison done here.

## 3. Data
See [DATASET.md](DATASET.md) for the full candidate comparison. Summary:

* 15,593 unique essays (after aggregating 173,266 discourse rows and removing one duplicate).
* Target: holistic score 1–6 (mean 3.36, SD 1.16 on the training split; 3 and 4 make up 59 %).
* Text: 144–1,656 words, median ≈ 385.
* Context inputs: grade level (4.5 % missing), task (independent / text-dependent), prompt
  (15), ELL status (5.1 % missing), economic disadvantage (22.7 % missing).
* Protected attributes (gender, race/ethnicity, disability) are **not** model inputs; they are
  used only for the fairness audit.
* Leakage-prone columns (discourse effectiveness labels, the corrupted `essay_word_count`) are
  excluded.

### 3.1 Key EDA findings (training split)
Figures: `reports/figures/eda_*.png`; numbers: `reports/results/eda_summary.json`.

| Finding | Evidence | Consequence |
|---|---|---|
| Scores concentrate on 3–4; 1 and 6 rare | 31.7 % / 26.9 % vs 3.9 % / 3.5 % | stratified split; expect regression to the mean |
| Length is the strongest single correlate | Spearman ρ(words, score) = 0.77 | length features included; flagged as gaming risk |
| Raw type-token ratio correlates *negatively* | ρ = −0.56 (but Guiraud ρ = +0.38) | use length-corrected diversity; explain artefact |
| Context matters | independent task 3.76 vs text-dependent 2.95; ELL 2.73 vs non-ELL 3.40; econ. disadv. 3.05 vs 3.69 | tabular configuration A is meaningful |
| Grade is not monotonic | grade 11: 4.66, grade 10: 3.09, grade 6: 2.40 | grade is confounded with prompt/provider |
| Prompt means range 2.40–4.54 | "A Cowboy Who Rode the Waves" lowest, "Summer projects" highest | vocabulary may encode prompt → Exp. 3 |
| "Low-score" words are prompt-specific | *cowboy, cattle, Luke* vs *effectively, additionally* | topic confound, not just quality |

## 4. Methodology
The full methodology (pipeline diagram, preprocessing table, NLP techniques with mathematical
intuition, hyper-parameter grids and protocol) is in [METHODOLOGY.md](METHODOLOGY.md). In
short:

1. **Split:** stratified 80/20 (12,474 / 3,119), seed 42. The test set is locked.
2. **Pipelines:** `ColumnTransformer` → regressor. Imputers, encoders, scalers, vocabularies,
   IDF weights and winsorising quantiles are fitted inside CV folds only.
3. **Experiment 1:** five text representations (+2 combinations) with Ridge, text only.
4. **Experiment 2:** configurations A/B/C × {Dummy, Linear, Ridge, Random forest, HistGradient
   Boosting}, plus Ridge on sparse TF-IDF combinations.
5. **Experiment 3:** GroupKFold by prompt to test generalisation to unseen prompts.
6. **Selection:** lowest mean 5-fold CV RMSE; single final evaluation on the test set.
7. **Analysis:** paired bootstrap CIs, permutation importance, Ridge coefficients, error by
   score/prompt, fairness audit.

## 5. Results
All numbers come from `reports/results/*.csv|json` (generated by `scorepred.train` and
`scorepred.evaluate`). CV = mean ± SD over 5 stratified folds of the training set; test = the
3,119 held-out essays. RMSE is in rubric points (scale 1–6).

### 5.1 Experiment 1 — text representations (Ridge, text only)

| Representation | CV RMSE | Test MAE | Test RMSE | Test R² | α |
|---|---|---|---|---|---|
| TF-IDF + linguistic | **0.570 ± 0.007** | 0.442 | 0.565 | 0.764 | 3 |
| MiniLM embeddings + linguistic | 0.594 ± 0.011 | 0.459 | 0.587 | 0.745 | 0.3 |
| TF-IDF (1–2-grams) | 0.617 ± 0.007 | 0.492 | 0.616 | 0.720 | 1 |
| Bag of Words | 0.647 ± 0.007 | 0.504 | 0.641 | 0.696 | 100 |
| TF-IDF + stop-word removal + lemmatisation | 0.653 ± 0.009 | 0.522 | 0.658 | 0.681 | 1 |
| Linguistic features (15) | 0.684 ± 0.015 | 0.513 | 0.668 | 0.670 | 0.1 |
| MiniLM embeddings | 0.782 ± 0.009 | 0.622 | 0.781 | 0.549 | 0.1 |
| *Reference: mean predictor* | *1.164* | *0.970* | *1.163* | *0.000* | |

![Exp 1](reports/figures/eval_02_text_representations.png)

**Observations.**
* TF-IDF beats raw counts (0.617 vs 0.647): IDF weighting and sub-linear TF help.
* **Stop-word removal + lemmatisation hurts** (0.653 vs 0.617). Function words and inflections
  carry style/grammar signal (*"argue that"*, *"does not"*, *"he go"*), which raters score.
* Frozen MiniLM embeddings alone are the weakest text representation (0.782): they encode
  *what* an essay is about better than *how well* it is written, and averaging chunks loses
  length information.
* The 15 linguistic features alone reach R² = 0.67, and they are **complementary** to both
  TF-IDF (0.617 → 0.570) and embeddings (0.782 → 0.594).

### 5.2 Experiment 2 — tabular vs. text vs. combined

| Config | Model | CV RMSE | Test MAE | Test MSE | Test RMSE | Test R² | Test QWK |
|---|---|---|---|---|---|---|---|
| **C** tab + TF-IDF + emb + ling | **Ridge** (α=3) | **0.560 ± 0.007** | 0.436 | 0.308 | **0.555** | **0.773** | **0.846** |
| C tab + TF-IDF + ling | Ridge (α=3) | 0.566 ± 0.006 | 0.438 | 0.313 | 0.560 | 0.769 | 0.841 |
| C tab + emb + ling | HistGradBoosting | 0.569 ± 0.011 | 0.433 | 0.311 | 0.558 | 0.770 | 0.842 |
| B TF-IDF + ling | Ridge (α=3) | 0.570 ± 0.007 | 0.442 | 0.319 | 0.565 | 0.764 | 0.838 |
| B emb + ling | HistGradBoosting | 0.573 ± 0.009 | 0.436 | 0.317 | 0.563 | 0.766 | 0.842 |
| C tab + emb + ling | Ridge (α=1) | 0.590 ± 0.011 | 0.453 | 0.336 | 0.580 | 0.752 | 0.829 |
| C tab + emb + ling | Linear regression | 0.592 ± 0.012 | 0.455 | 0.339 | 0.582 | 0.749 | 0.828 |
| B emb + ling | Ridge (α=0.3) | 0.594 ± 0.011 | 0.459 | 0.344 | 0.587 | 0.745 | 0.824 |
| B emb + ling | Linear regression | 0.596 ± 0.012 | 0.461 | 0.347 | 0.589 | 0.744 | 0.823 |
| C tab + emb + ling | Random forest | 0.604 ± 0.011 | 0.453 | 0.351 | 0.593 | 0.740 | 0.822 |
| B emb + ling | Random forest | 0.610 ± 0.010 | 0.457 | 0.360 | 0.600 | 0.734 | 0.815 |
| A tabular | HistGradBoosting | 0.951 ± 0.004 | 0.746 | 0.902 | 0.950 | 0.333 | 0.501 |
| A tabular | Random forest | 0.952 ± 0.004 | 0.744 | 0.903 | 0.950 | 0.333 | 0.508 |
| A tabular | Ridge | 0.958 ± 0.005 | 0.749 | 0.911 | 0.955 | 0.327 | 0.484 |
| A tabular | Linear regression | 0.958 ± 0.005 | 0.749 | 0.911 | 0.955 | 0.327 | 0.484 |
| A/B/C | Dummy (mean) | 1.164 ± 0.000 | 0.970 | 1.353 | 1.163 | 0.000 | 0.000 |

![Exp 2](reports/figures/eval_01_model_comparison.png)

**Final model (selected by CV):** Ridge (α = 3) on tabular + TF-IDF + MiniLM embeddings +
linguistic features. On the test set: **MAE 0.436, MSE 0.308, RMSE 0.555, R² 0.773,
QWK 0.846**; 64.9 % of rounded predictions match the human score exactly and 98.9 % are within
one point. Reloading the saved pipeline from disk reproduces these numbers exactly.

### 5.3 Does NLP improve prediction? (paired bootstrap, 2,000 resamples of the test set)

| Comparison (best of each config) | ΔRMSE | 95 % CI |
|---|---|---|
| B text vs A tabular | −0.385 | [−0.408, −0.363] |
| C combined vs A tabular | −0.395 | [−0.417, −0.373] |
| C combined vs B text | −0.010 | [−0.014, −0.005] |

* **Text features are responsible for almost all of the predictive power.** Moving from
  context only (R² 0.33) to text (R² 0.76) cuts RMSE by 40 %.
* **Context still adds a small, statistically reliable improvement** on top of text
  (−0.010 RMSE; CI excludes 0). Practically, this is small (≈ 2 % of the RMSE).
* Combining two *different* text views (sparse TF-IDF + dense embeddings) also helps:
  C tab+TF-IDF+ling 0.566 → C tab+TF-IDF+emb+ling 0.560 (CV).

### 5.4 Model families
* **Linear models dominate** with high-dimensional sparse text: Ridge on TF-IDF (50k features,
  12k essays) is both the best and the fastest model. Unregularised linear regression on the
  dense block is only slightly worse than Ridge because p = 400 ≪ n.
* **Gradient boosting** is the best model on *dense* features (0.569 for C, 0.573 for B),
  capturing non-linear interactions, but it cannot use the sparse TF-IDF block efficiently.
* **Random forests overfit most** (train RMSE 0.25 vs CV 0.60) and are the slowest (9–13 min per
  grid search on a laptop CPU).
* On the tabular block, all non-trivial models are similar (0.95–0.96): with 5 categorical/
  numeric variables there is little non-linearity to exploit.

### 5.5 Generalisation
* **Within the same distribution:** test RMSE (0.555) is at or slightly below CV RMSE (0.560) for
  every model, so there is no sign of over-fitting to the validation folds or of a lucky split.
  Train-fold RMSE (0.44) is lower than CV RMSE, the usual and expected optimism gap.
* **To unseen prompts (Experiment 3, GroupKFold by prompt):**

  | Best model of config | Random 5-fold CV RMSE | Unseen-prompt RMSE (mean ± SD) |
  |---|---|---|
  | A tabular (HGB) | 0.952 | 1.134 ± 0.084 |
  | B TF-IDF + ling (Ridge) | 0.570 | 0.664 ± 0.071 |
  | C tab + TF-IDF + emb + ling (Ridge) | 0.560 | 0.645 ± 0.085 |

  Error rises by ~15 % on prompts never seen in training. Part of what the model learns is
  prompt-specific (topic words, prompt-level score averages). The tabular model collapses almost
  to the mean predictor (1.134 vs 1.164) because its main signal *is* the prompt. Text models
  remain far better than chance, so most of what they learn transfers across topics.

![Exp 3](reports/figures/eval_08_prompt_generalisation.png)

### 5.6 Where does the model make mistakes?

| True score | n | Mean signed error | MAE |
|---|---|---|---|
| 1 | 122 | +0.75 | 0.75 |
| 2 | 644 | +0.28 | 0.46 |
| 3 | 989 | +0.10 | 0.39 |
| 4 | 839 | −0.13 | 0.39 |
| 5 | 416 | −0.32 | 0.47 |
| 6 | 109 | −0.63 | 0.63 |

![Pred vs true](reports/figures/eval_03_pred_vs_true.png)

* **Regression to the mean:** very weak essays are over-scored and excellent essays under-scored.
  This is typical of squared-error regression on an imbalanced target with few extreme examples,
  and it is the most important practical weakness.
* By prompt, MAE ranges from 0.40 (*Phones and driving*) to 0.49 (*Exploring Venus*); prompt
  biases are within ±0.1.
* The 20 largest errors (`reports/results/largest_errors.csv`) are mostly true 1s predicted as
  3–4 and true 6s predicted as 4.

### 5.7 Which features contribute most?
**Permutation importance** (test set, increase in RMSE when one input column is shuffled):
essay text **+0.971**, task +0.036, prompt +0.033, grade +0.006, ELL status +0.005,
economic status +0.0045.

![Permutation](reports/figures/eval_06_permutation_importance.png)

**Interpretable Ridge (TF-IDF + linguistic)** — largest weights:
* *Positive n-grams:* "however", "lastly", "may", "does not", "the author", "argue that",
  "although", "this would" — discourse connectives, hedging and source-referencing typical of
  developed argumentation.
* *Negative n-grams:* "stuff", "thats", "im", "gonna", "like that" — informal register and
  missing apostrophes — plus prompt-specific words ("cars", "Luke", "sun", "president") that
  reflect prompt-level score differences (the topic confound found in EDA).
* *Linguistic features:* length (log characters/words) and Guiraud's lexical diversity are
  positive; raw type-token ratio is negative once length is controlled (multicollinearity);
  lower-case "i" is negative.

![Coefficients](reports/figures/eval_07_ridge_coefficients.png)

### 5.8 Fairness audit (test set; attributes not used by the model)
MAE is similar across groups (0.42–0.48). Mean signed error is small everywhere
(−0.004 to +0.10): the model slightly over-predicts on average (+0.02), most for
"Two or more races/Other" (+0.10, n = 106), ELL "Missing" (+0.10, n = 159) and ELL students
(+0.07, n = 268, MAE 0.48, the highest). Gender: F +0.013, M +0.024. No group is
systematically under-scored. Small groups (e.g. American Indian/Alaskan Native, n = 13) have too
few essays for reliable conclusions.

![Fairness](reports/figures/eval_05_fairness.png)

### 5.9 Experiment 4 — fine-tuning a transformer on the GPU
**Setup.** `microsoft/deberta-v3-small` (He et al., 2021) with attention-masked mean pooling and a
linear regression head, trained end-to-end with MSE loss (`src/scorepred/finetune.py`). Essays are
tokenised up to 1,024 tokens (434 of 15,593 essays, 2.8 %, are truncated). Training used the same
train/test split as experiments 1–3. Fold 0 of the same seeded 5-fold CV (2,495 essays) was held
out as a validation set; the model trained on the remaining 9,979 essays. Hyperparameters were
fixed in advance (AdamW, learning rate 2e-5 for the encoder and 5e-4 for the head, linear warm-up
and decay, effective batch 8, 3 epochs, dropout off, bf16 mixed precision). A grid search was out
of budget at about 2.5 h per run. The checkpoint with the lowest validation RMSE (evaluated every
half epoch) was kept. The blend weight w in w·transformer + (1−w)·Ridge was chosen on the same
validation fold, where the Ridge partner was refitted without that fold. The test set was
predicted once.

To fit a 6 GB RTX 3050, the 98M-parameter word-embedding table was frozen (42.9M trainable
parameters) and gradient checkpointing was used; peak GPU memory was 4.0 GB and training took
145 min. One engineering issue is worth recording: the installed `transformers` release loads
DeBERTa's weights in float16, and Adam's ε = 1e-8 underflows to zero in float16, so the first
update produced NaN. Loading float32 master weights (with bf16 autocast for the forward pass)
fixed it, and a unit test guards against it.

**Results.**

| Model (test set, n = 3,119) | Trained on | Val. RMSE | MAE | MSE | RMSE | R² | QWK |
|---|---|---|---|---|---|---|---|
| Ridge C (selected by CV, deployed in the app) | 12,474 essays | 0.556 | 0.436 | 0.308 | 0.555 | 0.773 | 0.846 |
| Fine-tuned DeBERTa-v3-small | 9,979 essays | 0.518 | 0.415 | 0.275 | 0.524 | 0.797 | 0.862 |
| **Blend 0.75 × DeBERTa + 0.25 × Ridge** | — | **0.512** | **0.408** | **0.265** | **0.515** | **0.804** | **0.862** |

Validation RMSE by half epoch: 0.634, 0.555, 0.619, 0.529, 0.529, **0.518** (selected, epoch 3).
Paired bootstrap on the test set (2,000 resamples): transformer − Ridge ΔRMSE −0.031 [−0.042,
−0.020]; blend − Ridge −0.040 [−0.048, −0.031].

| True score | n | Ridge mean error | DeBERTa mean error | Blend mean error |
|---|---|---|---|---|
| 1 | 122 | +0.75 | +0.60 | +0.63 |
| 2 | 644 | +0.28 | +0.22 | +0.23 |
| 3 | 989 | +0.10 | +0.01 | +0.03 |
| 4 | 839 | −0.13 | −0.16 | −0.15 |
| 5 | 416 | −0.32 | −0.25 | −0.27 |
| 6 | 109 | −0.63 | −0.52 | −0.55 |

**Interpretation.** A transformer that reads the whole essay in order and adapts all of its
encoder layers to the scoring task captures more than bag-of-n-grams and frozen chunk embeddings,
even with 20 % less training data. Its errors are only partly shared with Ridge, so blending
helps. The validation fold, not the test set, gave a 0.75 weight to the transformer. Extreme
scores are still pulled toward the mean, which is an MSE-loss and class-imbalance effect rather
than a representation one. **Caveats:** one random seed and one validation fold, so run-to-run
variance is not estimated. The best checkpoint was the last one, so more epochs might help
further. Experiment 3 (unseen prompts) and the fairness audit were not repeated for the
transformer. The Ridge model stays the deployed model because it is about 1 MB, runs on any CPU
and can be explained with coefficients, whereas the transformer is 565 MB, needs a GPU to be
practical and is a black box.

## 6. Discussion

### 6.1 Hypotheses
* **H1 supported.** Text explains 76 % of score variance vs 33 % for context.
* **H2 supported, but the effect is small.** Context improves RMSE by 0.010 (95 % CI
  [0.005, 0.014]).
* **H3 supported.** Aggressive normalisation (stop words + lemmatisation) is worse than plain
  TF-IDF; linguistic features complement lexical ones.

### 6.2 What the model has learned — and what it has not
The model captures surface and lexical correlates of quality (length, vocabulary range, register,
connectives, mechanics) together with prompt effects. It does **not** read arguments the way a
rater does: it cannot check whether claims are supported or whether evidence is used correctly.
The prompt-holdout experiment shows part of the signal is topic-bound.

### 6.3 Correlation vs. causation
All relationships are observational. Longer essays score higher, but adding words would not make
an essay better. ELL and economically disadvantaged students score lower on average. That is a
marker of unequal language exposure and resources, not a cause inside the student. The
model must not be used to infer individual ability from demographics; in this model, demographic
context contributes almost nothing once the text is known (permutation importance ≤ 0.006).

### 6.4 Computational notes
Training all experiments takes ≈ 45–50 min on a 20-thread laptop CPU (6 parallel workers), dominated by random-forest
grids. MiniLM embeddings of all essays take 1,031 s on CPU and **95 s on an NVIDIA RTX 3050
GPU** (identical vectors, cosine similarity 1.00000); the embedder uses the GPU automatically
when available. Ridge inference for a single essay takes well under a second.

## 7. Limitations
1. **Target scope:** a holistic *writing* score, not overall academic performance (GPA, exams).
2. **Shortcut features:** length and prompt-specific vocabulary are predictive but gameable.
3. **Regression to the mean:** extreme scores (1 and 6) are poorly predicted.
4. **Generalisation:** ~15 % higher error on unseen prompts; untested on other rubrics, countries,
   grade bands or non-argumentative genres.
5. **Confounding:** grade, prompt and data provider (state) are entangled in the corpus.
6. **Frozen embeddings in the deployed model:** the Ridge model uses MiniLM as a frozen feature
   extractor. The fine-tuned DeBERTa (experiment 4) is more accurate but is evaluated with one
   seed and one validation fold, and is too large for the app.
7. **Label noise:** human scores have rater disagreement; the model cannot exceed rater
   reliability, and we only have one score per essay.
8. **Fairness:** small groups have uncertain estimates; slight over-prediction for ELL students.
9. **Not for high-stakes use** without human oversight.

## 8. Future work
* Extend experiment 4: DeBERTa-v3-base/large, more epochs, several seeds and a 5-fold ensemble of
  fine-tuned models (each ~2.5 h on the RTX 3050), plus the prompt-holdout and fairness analyses.
* Ordinal regression or class-balanced losses to reduce regression to the mean.
* Prompt-independent features (argument structure from the PERSUADE discourse annotations used as
  an *auxiliary* training task, not as inputs).
* Use the separate PERSUADE 2.0 test release as an external validation set.
* Calibrated prediction intervals (e.g. conformal prediction) instead of ± RMSE.
* Feedback generation: explain *which* features lowered a score.

## 9. Conclusion
NLP is what makes student writing-score prediction work: text features raise R² from 0.33 to
0.76, and combining them with student context gives a small but statistically reliable further
gain (final test RMSE 0.555, R² 0.773, QWK 0.846). Fine-tuning a transformer end-to-end on a GPU
improves this further (RMSE 0.524; blended with Ridge 0.515, R² 0.804). Simple, well-regularised linear models on
TF-IDF and interpretable linguistic features are as accurate as tree ensembles and faster.
Remaining weaknesses are regression to the mean and partial dependence on prompt-specific
vocabulary.

## References
* Attali, Y., & Burstein, J. (2006). Automated essay scoring with e-rater® V.2. *The Journal of
  Technology, Learning and Assessment, 4*(3).
* Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32.
  https://doi.org/10.1023/A:1010933404324
* Cohen, J. (1968). Weighted kappa: Nominal scale agreement provision for scaled disagreement or
  partial credit. *Psychological Bulletin, 70*(4), 213–220. https://doi.org/10.1037/h0026256
* Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student
  performance. *Proceedings of the 5th Future Business Technology Conference*, 5–12.
* Crossley, S. A., Baffour, P., Tian, Y., Franklin, A., Benner, M., & Boser, U. (2024). A
  large-scale corpus for assessing written argumentation: PERSUADE 2.0. *Assessing Writing, 61*,
  100865. https://doi.org/10.1016/j.asw.2024.100865
* Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals
  of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
* Guiraud, P. (1954). *Les caractères statistiques du vocabulaire*. Presses Universitaires de
  France.
* He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style
  pre-training with gradient-disentangled embedding sharing. *arXiv:2111.09543*.
* Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal
  problems. *Technometrics, 12*(1), 55–67.
* Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset.
  *Scientific Data, 4*, 170171. https://doi.org/10.1038/sdata.2017.171
* Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of FAT\* 2019*,
  220–229. https://doi.org/10.1145/3287560.3287596
* Page, E. B. (1966). The imminence of grading essays by computer. *Phi Delta Kappan, 47*(5),
  238–243.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
  Learning Research, 12*, 2825–2830.
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese
  BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*. https://doi.org/10.18653/v1/D19-1410
* Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval.
  *Information Processing & Management, 24*(5), 513–523.
  https://doi.org/10.1016/0306-4573(88)90021-0
* Taghipour, K., & Ng, H. T. (2016). A neural approach to automated essay scoring. *Proceedings
  of EMNLP 2016*, 1882–1891. https://doi.org/10.18653/v1/D16-1193
* Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention
  distillation for task-agnostic compression of pre-trained transformers. *Advances in Neural
  Information Processing Systems 33*.

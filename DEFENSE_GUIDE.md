# How to Defend This Project in Front of Your Professor

A study guide: the story of the project from start to finish, the reasoning behind each decision,
and prepared answers to likely questions. Every number here comes from `reports/results/`.

---

## 1. The 60-second pitch
> "I predict students' holistic writing scores, 1 to 6, from their essays plus the student
> information available before grading. I used PERSUADE 2.0, a peer-reviewed, CC BY 4.0 corpus of
> 15,593 real essays by U.S. students in grades 6–12. I compared five NLP representations and five
> regression model families in three configurations: context only, text only, and both. Context
> alone explains a third of the variance (R² 0.33). Adding NLP features raises it to 0.77. The final
> model is a Ridge regression on TF-IDF n-grams, MiniLM sentence embeddings, 15 linguistic features
> and the student context. On a held-out test set it is off by 0.44 points on average, with QWK
> 0.85. Context adds a small but statistically significant gain on top of text. Fine-tuning a
> DeBERTa transformer end-to-end on my laptop GPU improves this further, to RMSE 0.524, or 0.515
> blended with Ridge (R² 0.80). The main weaknesses are regression to the mean and partial
> reliance on prompt-specific vocabulary."

## 2. Problem statement and why NLP is relevant
* **Problem:** predict a human rater's holistic essay score (regression, target 1–6).
* **Why NLP:** the score is a judgement *of a text*. Tabular student-performance data
  (attendance, demographics) only describes the student indirectly. NLP turns the text into
  numbers a model can learn from: words, phrases, style, structure and meaning.
* **Why regression instead of classification:** the scale is ordinal and evenly spaced.
  Predicting 5 for a true 6 is a smaller mistake than predicting 2, and MAE/RMSE capture that
  where accuracy does not.

## 3. Dataset selection: what to say
* I needed four things: (1) a real academic score, (2) **real** student-written text, (3) student
  context for the same students, and (4) thousands of records with an open licence.
* UCI Student Performance and OULAD are real but contain **no text**. The popular Kaggle student
  datasets are **synthetic or fictional**. ASAP essays have **no student context**. ELLIPSE is good
  but smaller and limited to English learners.
* I **refused** to merge unrelated datasets or generate fake text, because that would fabricate
  observations.
* **Honest framing:** the target is a writing score, which is one facet of academic performance,
  not GPA.

## 4. Preprocessing decisions (and why)
| Decision | Why |
|---|---|
| Aggregate 173k discourse rows to 15,594 essays | the target and inputs are essay-level |
| Drop duplicate text (1) | duplicates across train/test would inflate scores |
| Blank `" "` → missing | it is not a real category |
| **Recompute word counts** | the dataset column is corrupted (14,714 listed vs 355 actual) |
| Median imputation **+ missing indicator** | missingness is informative (one provider has no grade) |
| "Missing" category + one-hot (`handle_unknown="ignore"`) | keeps rows and handles unseen prompts at inference |
| Scaling | Ridge penalises all coefficients equally, so features need comparable scales |
| Winsorise linguistic features (train 1st/99th percentile) | robust to extreme essays without deleting test rows |
| Exclude gender/race/disability | ethics: used only to audit errors |
| Exclude discourse-effectiveness labels | they are human quality judgements, i.e. **target leakage** |

**Leakage prevention:** everything that learns from data sits inside one scikit-learn
`Pipeline`/`ColumnTransformer`, so it is refitted on the training folds in every CV split. The
test set is used exactly once. A unit test proves that words appearing only in test essays never
enter the TF-IDF vocabulary.

## 5. NLP techniques and their mathematical intuition
* **Tokenisation and normalisation:** split text into words with a regex and unify
  Unicode/quotes/whitespace. Case and punctuation are kept for the linguistic features, because
  mechanics are part of what raters judge.
* **Bag of Words:** a vector of word counts. Simple, but long essays get large counts and common
  words dominate.
* **TF-IDF:** `w(t,d) = (1 + log tf(t,d)) · (log((1+N)/(1+df(t))) + 1)`, then L2-normalised.
  A term matters if it is frequent in *this* essay but rare *across* essays. Bigrams capture
  phrases such as "argue that" and "in conclusion".
* **Stop-word removal + lemmatisation:** maps "studies"/"studying" to "study" and drops "the",
  "is". I tested it and it made results **worse** (0.653 vs 0.617 CV RMSE). Function words and
  inflections carry grammar and style signal.
* **Linguistic features:** length, sentence statistics, word length, type-token ratio,
  **Guiraud's index V/√N**, punctuation, capitalisation, lower-case "i". TTR falls mechanically
  with length (ρ = −0.56 with score), while Guiraud corrects for this (ρ = +0.38).
* **Sentence embeddings (MiniLM):** a distilled transformer that maps text to a 384-d vector, so
  similar meanings give nearby vectors. Essays are longer than its 256-token limit, so I split
  them into 180-word chunks, embed each chunk and average. The encoder is frozen, so it learns
  nothing from my data and cannot leak test information.
* **Ridge regression:** minimises `‖y − Xw‖² + α‖w‖²`. With 50,000 TF-IDF features and 12,474
  essays, ordinary least squares is under-determined. The L2 penalty shrinks weights, handles
  correlated features, and α is tuned by cross-validation.

## 6. Machine-learning algorithms (one line each)
* **Dummy (mean):** the floor. Any useful model must beat RMSE 1.164.
* **Linear regression:** unregularised reference.
* **Ridge:** regularised linear model. Best with sparse high-dimensional text.
* **Random forest:** averages many deep trees on bootstrap samples (variance reduction). It
  captures non-linearity but overfit here (train 0.25 vs CV 0.60 RMSE).
* **Histogram gradient boosting:** trees added sequentially to fix residuals. Best on dense
  features (0.569), but it can't use the 50k sparse TF-IDF features efficiently.

## 7. Experimental setup
1. A stratified 80/20 split with seed 42 gives 12,474 training and 3,119 test essays.
2. Every model is tuned with `GridSearchCV` using 5-fold stratified CV on the training set only.
3. Experiment 1 compares 7 text representations with Ridge. Experiment 2 compares
   configurations A/B/C × 5 models (+3 sparse Ridge rows). Experiment 3 tests on unseen
   prompts with GroupKFold.
4. The final model is chosen by the lowest mean CV RMSE, then evaluated once on the test set.
5. A paired bootstrap (2,000 resamples) gives confidence intervals for differences between
   configurations.
6. Experiment 4 fine-tunes DeBERTa-v3-small on the GPU. A validation fold carved out of the
   training set picks the checkpoint and the blend weight with Ridge; the test set is used once.

## 8. Metrics and how to read the results
| Metric | Final model | Meaning |
|---|---|---|
| MAE | 0.436 | on average 0.44 rubric points away from the human score |
| MSE | 0.308 | squared error; punishes big misses |
| RMSE | 0.555 | typical error in score points (the selection metric) |
| R² | 0.773 | 77 % of score variance explained (vs predicting the mean) |
| QWK | 0.846 | agreement statistic used in essay scoring; above 0.8 is generally considered strong |
| ±1 accuracy | 98.9 % | rounded prediction within one point |

Comparison of the best model in each configuration (test RMSE / R²):
**A 0.950 / 0.33**, **B 0.565 / 0.76**, **C 0.555 / 0.77**.
Bootstrap: B vs A −0.385 [−0.408, −0.363]. C vs B −0.010 [−0.014, −0.005].

## 9. Results interpretation
* **NLP provides most of the predictive power.** Context alone gets R² 0.33, mostly from task and
  prompt.
* **Context still helps a little**, and the bootstrap CI excludes zero, so the gain is real. It is
  small because the text already reflects most of what the context says.
* **Linear beats non-linear** here. This is typical for text, where the signal is spread over many
  weak features rather than a few strong interactions.
* **No overfitting to the validation process:** test RMSE (0.555) ≈ CV RMSE (0.560).
* **Generalisation limit:** on prompts never seen in training, RMSE rises to 0.645 (+15 %). Part
  of the signal is topic vocabulary.
* **Error pattern:** regression to the mean (true 1s over-predicted by +0.75, true 6s
  under-predicted by −0.63).

## 10. Technical limitations (say them before you are asked)
1. The target is a writing score, not overall achievement.
2. Length and prompt words are shortcuts: padding an essay could raise the prediction.
3. Extreme scores are predicted poorly.
4. The model is tied to these 15 prompts, this rubric and U.S. grades 6–12.
5. Grade, prompt and state are confounded in the data.
6. The fine-tuned transformer (Experiment 4) was run once (one seed, one validation fold), and
   the deployed app uses the smaller Ridge model.
7. There is one human score per essay, so label noise caps achievable accuracy.
8. Associations are correlational, not causal.

---

## 11. Likely professor questions, with answers

**Q1. Isn't predicting an essay score from the essay circular, i.e. target leakage?**
No. Leakage means using information that would not be available at prediction time or that
encodes the label itself. The essay is the *input* a rater sees. What would be leakage is using
the corpus's discourse-*effectiveness* annotations (human quality ratings) or the score itself,
and I excluded those. This is exactly the setting of automated essay scoring.

**Q2. Where is the NLP? Isn't this just machine learning?**
The text goes through tokenisation, normalisation, n-gram TF-IDF weighting, lemmatisation (as an
ablation), hand-crafted linguistic analysis (sentence segmentation, lexical diversity) and a
pretrained transformer encoder. Experiment 1 compares these representations, and permutation
importance shows the text column is responsible for almost all of the accuracy (+0.97 RMSE when
shuffled).

**Q3. Why did stop-word removal and lemmatisation make things worse? Textbooks recommend them.**
They help when *topic* matters (e.g. retrieval). Here *style and grammar* matter. Function words
("however", "although", "does not") and verb forms mark argument structure and correctness, and
the Ridge coefficients confirm that such words carry the largest positive weights. Removing them
throws signal away: CV RMSE went from 0.617 to 0.653.

**Q4. Why is Ridge better than random forest or gradient boosting?**
TF-IDF has 50,000 sparse dimensions and only 12,474 essays. Linear models with L2 regularisation
handle this well. Trees split on one feature at a time and cannot use thousands of weak lexical
signals efficiently. Random forest also overfit (train 0.25 vs CV 0.60). On dense embeddings,
gradient boosting was competitive (0.569), but with TF-IDF Ridge was best and much faster.

**Q5. How do you know the improvement from adding context isn't just noise?**
Paired bootstrap on the test set with 2,000 resamples: ΔRMSE −0.010, 95 % CI [−0.014, −0.005].
The interval excludes zero. It's also consistent with CV (0.570 → 0.560). I describe the effect
as statistically reliable but practically small.

**Q6. Did you tune on the test set?**
No. All tuning and selection used 5-fold CV on the training set. The test set was evaluated once
for the selected model. I report other candidates' test scores for transparency, but they played
no part in any choice. The final model's test RMSE (0.555) is close to its CV RMSE (0.560).

**Q7. Precomputing embeddings for all essays — isn't that leakage?**
No. The MiniLM encoder is pretrained and frozen. Nothing in it is fitted to my data, so an
essay's embedding is the same whether it's computed alone or with others. The cache only saves
time. TF-IDF *is* fitted, so it stays inside the CV pipeline.

**Q8. Why RMSE for selection rather than MAE?**
RMSE penalises large mistakes more, and on a 1–6 scale a 2-point error is much worse than two
1-point errors. MAE is reported too. By test MAE, the top three models are within 0.005 of each
other (gradient boosting on dense features is marginally lower, 0.433 vs 0.436). That's why
the selection metric was fixed in advance rather than picked after seeing results.

**Q9. What is QWK and why report it?**
Cohen's quadratically weighted kappa measures agreement between two raters on an ordinal scale,
penalising disagreements by squared distance and correcting for chance. It's the standard metric
in essay-scoring research, so it makes the results comparable to that literature.

**Q10. Why is the error worst for scores 1 and 6?**
These classes have only about 4 % of the essays each, and squared-error regression shrinks
predictions toward the mean. Ordinal regression or class-weighted losses could help; I list
this as future work.

**Q11. Is the model biased?**
I audited errors by gender, race/ethnicity, disability, ELL and economic status. None of these
except ELL/economic are inputs. MAE ranges from 0.42 to 0.48 across groups, and mean signed
error from −0.004 to +0.10. No group is systematically under-scored. ELL students have the
largest MAE (0.48) and a slight over-prediction (+0.07). Small groups (e.g. n = 13) are too
small to draw conclusions.

**Q12. Why use ELL and economic status at all?**
They're standard context variables in educational research and were part of the "tabular"
comparison. Their permutation importance in the final model is tiny (≤ 0.006 RMSE), so the model
does not rely on them. A deployed version could drop them with almost no loss, which I would
recommend.

**Q13. Does the model understand argument quality?**
Only indirectly. It learns correlates (connectives, vocabulary range, length, mechanics, register)
and some prompt-specific vocabulary. The unseen-prompt experiment (0.560 → 0.645 RMSE) shows this.
It doesn't verify claims or evidence.

**Q14. Correlation vs causation: longer essays get higher scores, so should students write more?**
Not necessarily. Length correlates with development of ideas (ρ = 0.77), but writing more without
better content wouldn't make an essay better. The model can be gamed this way, which is why it
must not be used for grading.

**Q15. Did you try fine-tuning a transformer like BERT/DeBERTa?**
Yes, in Experiment 4. I fine-tuned DeBERTa-v3-small end-to-end on my RTX 3050 GPU (145 min, up
to 1,024 tokens). Test RMSE fell from 0.555 to 0.524 (R² 0.797, QWK 0.862), and a blend with
Ridge reached 0.515 (R² 0.804). Both bootstrap CIs exclude zero. The checkpoint and blend weight
were chosen on a validation fold of the training set, never the test set. Why it helps: it reads
the essay in order and adapts every layer to the scoring task, while TF-IDF ignores order and
MiniLM was frozen. Why it isn't the app's model: it's 565 MB and needs a GPU, while Ridge is
1 MB, runs on any CPU and is explainable. Honest caveats: one seed, one validation fold, and no
hyperparameter search (each run costs ~2.5 h).

**Q15b. Why did you get NaN losses at first?**
The installed `transformers` release loaded DeBERTa's weights in float16. Adam divides by
√v + ε with ε = 1e-8, which rounds to zero in float16, so the first update divided by zero.
The fix is standard mixed precision: fp32 master weights, with bf16 autocast for speed. A unit
test now checks that the weights are float32.

**Q15c. Isn't comparing one validation fold against 5-fold CV unfair?**
It's a weaker estimate, and I say so. Two things support the result: the Ridge model scores
0.556 on the same validation fold, matching its CV mean of 0.560, so the fold isn't unusually
easy; and the test-set bootstrap CI for the improvement, [−0.042, −0.020], excludes zero.

**Q16. How would you use this responsibly?**
As formative feedback for students and teachers, with the uncertainty (±0.55) and rubric meaning
shown, a human in the loop, and no high-stakes decisions. This is documented in the model card.

**Q17. How can someone reproduce your results?**
Clone the repo, install the pinned requirements, then run `acquire`, `load`, `train` and
`evaluate`. Seeds are fixed, the split IDs are saved in `reports/results/split.json`, and a test
checks that the saved model reproduces the reported test RMSE.

**Q18. What surprised you?**
(1) The dataset's own word-count column was wrong. (2) Lemmatisation hurt. (3) Frozen sentence
embeddings were weaker than TF-IDF on their own but complementary. (4) An early bug, where
scikit-learn skips lower-casing when a custom preprocessor is given, made TF-IDF case-sensitive.
I caught it in the coefficient plot, fixed it, added a regression test and re-ran everything.

## 12. Files to study, in this order
1. `README.md`: overview and results.
2. `DATASET.md`: why this dataset and how it was cleaned.
3. `METHODOLOGY.md`: the protocol and NLP theory.
4. `src/scorepred/data/load.py`: cleaning.
5. `src/scorepred/nlp/text_cleaning.py`, `linguistic_features.py`, `embeddings.py`: the NLP.
6. `src/scorepred/features.py`: the leakage-free ColumnTransformer for configurations A/B/C.
7. `src/scorepred/train.py`: CV, grid search, selection.
8. `src/scorepred/evaluate.py`: metrics, bootstrap, importance, fairness.
9. `src/scorepred/predict.py`: validation and inference used by the app.
10. `notebooks/01_data_exploration.ipynb`, `02_experiments_and_results.ipynb`.
11. `PROJECT_REPORT.md` and `MODEL_CARD.md`.

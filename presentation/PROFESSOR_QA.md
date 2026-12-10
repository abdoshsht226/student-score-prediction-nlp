# Professor Q&A preparation

40 likely questions with answers based on **this** project's code and results. Every number is
taken from `reports/results/` (CSV/JSON) and matches the slides.
Quick map: Q1–6 problem and data · Q7–13 NLP · Q14–18 models · Q19–26 protocol, metrics and
results · Q27–34 limitations · Q35–40 engineering and next steps.

---

## Problem and data

**Q1. Why is this an NLP project and not just a machine-learning project?**
The main input is free text, and most of the project is about turning it into useful numbers. The
essay goes through:
- Unicode normalisation and tokenisation;
- n-gram TF-IDF weighting;
- stop-word removal and WordNet lemmatisation (as an ablation);
- sentence segmentation and 15 hand-built linguistic measures, such as Guiraud's lexical diversity;
- a pretrained transformer encoder (MiniLM), and in Experiment 4 a fine-tuned DeBERTa transformer.

Experiment 1 compares seven text representations. The evidence that NLP carries the result:
- Removing text drops test R² from 0.773 to 0.333.
- Shuffling the essay text raises RMSE by 0.971, against 0.036 at most for any context field.

**Q2. Why did you select PERSUADE 2.0?**
We needed four things together:
1. a real academic score;
2. real text written by the students;
3. context about the same students;
4. thousands of records with an open licence.

We compared eight candidates:
- UCI Student Performance and the Open University dataset are real but contain no text.
- The popular Kaggle student datasets are described as synthetic.
- ASAP essays have no student information.

PERSUADE 2.0 (Crossley et al., 2024, *Assessing Writing*; CC BY 4.0) is the only one with all
four. We refused to merge unrelated datasets, because that would pair records of different
students and create fabricated observations.

**Q3. What is the target variable?**
`holistic_essay_score`: an integer from 1 to 6 given by trained raters using an SAT-style rubric.
The model predicts a continuous value, clipped to [1, 6]. The app also rounds it to the nearest
rubric level for display. It is a *writing* score: one real, graded part of academic performance,
not overall GPA.

**Q4. Isn't predicting an essay's score from the essay circular, i.e. target leakage?**
No. Leakage means using information that wouldn't be available at prediction time, or that encodes
the label itself. The essay is exactly what the rater sees; that is the input in automated essay
scoring. What *would* leak is the corpus's discourse-effectiveness annotations, which are human
ratings of each argument's quality, so we excluded them. We also excluded the score itself and
any derived columns.

**Q5. Why is preprocessing important here? Give examples from your project.**
Because the raw data was not model-ready:
- The file has one row per discourse element (173,266 rows), but the target is per essay, so we
  aggregated to 15,594 essays.
- One essay text was duplicated. A copy in both train and test would inflate scores, so we
  removed it (leaving 15,593).
- Blank strings had to become proper missing values.
- The dataset's own word-count column is corrupted for some essays, so we recompute length from
  the text.
- Context features need imputation, encoding and scaling, because Ridge penalises all weights
  equally.

Without these steps the results would be wrong or leaky.

**Q6. How did you handle missing values?**
Inside the pipeline, fitted on training folds only:
- **Numeric** (grade): median imputation plus a missing-value indicator. Missingness is
  informative: one data provider has no grade at all.
- **Categorical**: a constant "Missing" category, then one-hot encoding with
  `handle_unknown="ignore"`.

No rows are dropped. Missing rates in training: grade 4.5%, English-learner status 5.1%, economic
status 22.7%.

## NLP techniques

**Q7. What is tokenisation, and how do you do it?**
Splitting text into units (tokens) that become features.
- **TF-IDF / bag-of-words:** scikit-learn's default pattern, words of 2 or more alphanumeric
  characters, after lower-casing. Unigrams and bigrams are used for TF-IDF.
- **Linguistic features:** a regex word tokeniser that keeps contractions such as *don't*, plus a
  sentence splitter.
- **MiniLM / DeBERTa:** their own sub-word tokenisers (WordPiece for MiniLM, SentencePiece for
  DeBERTa), which split rare words into pieces.

**Q8. What is lemmatisation, and how does it differ from stemming?**
Lemmatisation maps a word to its dictionary form using a vocabulary ("studies" → "study",
"was" → "be"). Stemming chops suffixes by rules and can produce non-words ("studies" → "studi").
We implemented WordNet lemmatisation in the `tfidf_lemma` variant. We did not use stemming, since
it addresses the same need.

**Q9. What is TF-IDF?**
A weighting that scores a term highly if it is frequent in *this* document but rare across *all*
documents. Each essay becomes a vector with one dimension per vocabulary term: 50,000 word
unigrams and bigrams, kept if they appear in at least 3 essays and in no more than 90% of them.
Common words get low weight; distinctive words and phrases get high weight.

**Q10. How does TF-IDF work mathematically?**
As configured in scikit-learn (`sublinear_tf=True`, smooth idf):
- tf′(t,d) = 1 + ln tf(t,d)
- idf(t) = ln[(1 + N)/(1 + df(t))] + 1
- w = tf′ · idf, then each essay vector is normalised to unit L2 length.

Worked example from slide 10, three documents:
- "students" is in all 3: idf = ln(4/4) + 1 = 1.000, weight in d1 = 0.373.
- "learn" is only in d1: idf = ln(4/2) + 1 = 1.693, weight = 0.632.

The log tf stops long essays dominating through raw counts, and L2 normalisation makes short and
long essays comparable.

**Q11. Textbooks recommend stop-word removal and lemmatisation. Why did they make your results
worse?**
They help when *topic* matters, as in search. Here *style and grammar* matter. Function words
("however", "although", "does not") and inflections mark argument structure and correctness,
which raters reward. Removing them throws signal away: CV RMSE went from 0.617 (plain TF-IDF) to
0.653. This is an empirical finding from Experiment 1, not an assumption.

**Q12. What are your linguistic features, and why Guiraud's index?**
Fifteen interpretable measures:
- log word and character counts;
- sentence and paragraph counts;
- mean and standard deviation of sentence length;
- mean word length and the share of long words;
- type-token ratio and Guiraud's index V/√N;
- stop-word ratio, commas per sentence and punctuation per word;
- the share of capitalised sentences and the rate of lower-case "i".

The raw type-token ratio falls mechanically as texts get longer, so it correlates *negatively*
with score (ρ = −0.56). Guiraud's index corrects for length and correlates positively (ρ = +0.38).
The features are winsorised at the training 1st/99th percentiles and then standardised.

**Q13. What are sentence embeddings, and why split essays into chunks?**
A pretrained transformer (all-MiniLM-L6-v2, 384 dimensions) maps text to a vector where similar
meanings lie close together. Its input limit is 256 word pieces, and essays are longer, so we
split each essay into 180-word chunks, embed each chunk, and average them. The encoder is frozen:
it learns nothing from our data, so caching its outputs cannot leak test information. On its own
it was the weakest representation (CV RMSE 0.782), but it added information when combined with
other features.

## Models

**Q14. Why Ridge rather than plain linear regression?**
Ridge minimises ‖y − Xw‖² + α‖w‖². With 50,000 sparse TF-IDF features and 12,474 essays, ordinary
least squares is under-determined and unstable with correlated features. The L2 penalty shrinks
weights toward zero and trades a little bias for much less variance. α was tuned over
{0.1, 0.3, 1, 3, 10, 30, 100} by cross-validation; α = 3 won for the final model.

**Q15. How do random forest and gradient boosting work, and why didn't they win?**
- **Random forest:** averages 300 deep decision trees, each grown on a bootstrap sample with a
  random subset of features, which reduces variance.
- **Histogram gradient boosting:** adds shallow trees one after another, each fitted to the
  previous trees' errors, with early stopping.

Text signal is spread over thousands of weak lexical features, which linear models use well and
trees split on one at a time. Trees can't efficiently use 50,000 sparse columns, so they ran on
the dense blocks (context, embeddings, linguistic features). Gradient boosting was competitive
there (CV RMSE 0.569 vs Ridge's 0.560). The random forest overfit: training RMSE 0.25 against
CV 0.60.

**Q16. Why use machine learning for score prediction at all?**
The relationship between text and score is too complex to write as rules. Thousands of word
patterns, length, diversity and mechanics interact, and raters weigh them implicitly. Supervised
learning estimates that mapping from 12,474 human-scored examples, and we can measure how well it
generalises.

**Q17. Why regression instead of classification?**
The 1–6 scale is ordinal and evenly spaced. Predicting 5 for a true 6 is a much smaller error
than predicting 2. Classification accuracy treats both as equally wrong; MAE and RMSE don't.
Regression also gives a continuous score with an uncertainty band. For comparability we still
report rounded accuracy (64.9% exact, 98.9% within ±1) and QWK.

**Q18. What is overfitting, and did you see it?**
Overfitting is fitting noise in the training data so that performance on new data suffers. We
detect it by comparing training error with cross-validated error:
- The random forest clearly overfit (0.25 vs 0.60).
- For the selected Ridge model the gap is moderate (0.44 vs 0.56).
- Its test RMSE (0.555) matches its CV RMSE (0.560), so there is no overfitting to the
  validation process.

## Protocol, metrics and results

**Q19. How did you prevent data leakage?**
1. Every step that learns from data (imputers, scalers, encoders, TF-IDF vocabulary and IDF
   weights, winsorising limits) is inside one scikit-learn Pipeline/ColumnTransformer, refitted
   on the training part of every CV fold.
2. The test set (3,119 essays) was used once, for the selected model.
3. The duplicate essay was removed before splitting.
4. Quality annotations and protected attributes were excluded.
5. The MiniLM encoder is frozen, so pre-computing embeddings is safe.
6. A unit test proves that words appearing only in test essays never enter the vocabulary.

**Q20. Did you tune hyperparameters or choose the model using the test set?**
No. All tuning and selection used 5-fold stratified CV on the 12,474 training essays, and the
selection rule (lowest mean CV RMSE) was fixed in advance. Test scores of the other candidates
are shown for transparency but played no part in any choice.

**Q21. Why MAE and RMSE?**
Both are in score points, so they are easy to interpret:
- MAE (0.436) is the average miss.
- RMSE (0.555) squares errors before averaging, so large misses cost more. On a 1–6 scale, being
  2 points off is worse than two 1-point misses.

We also report MSE (0.308), which is RMSE squared.

**Q22. Gradient boosting has a slightly lower test MAE than your selected model. Why isn't it the
winner?**
Because the winner was decided by the pre-registered criterion, CV RMSE, before we looked at the
test set: Ridge 0.560 against gradient boosting's 0.569. Picking whichever model looks best on
the test set afterwards would be tuning on the test set. The MAE difference is small (0.433 vs
0.436), and Ridge's test RMSE is also lower (0.555 vs 0.558).

**Q23. What does R² mean, and is 0.773 good?**
R² = 1 − SS_res/SS_tot: the share of the variance in scores that the model explains, compared
with always predicting the mean. 0 means no better than the mean; 1 means perfect. 0.773 means
about 77% of the variation is explained. Human raters also disagree, so a perfect R² is
impossible.

**Q24. Which model performed best?**
Under the main protocol, Ridge (α = 3) on context + TF-IDF + MiniLM + linguistic features:
CV RMSE 0.560 ± 0.007, test MAE 0.436, MSE 0.308, RMSE 0.555, R² 0.773, QWK 0.846. That is the
model in the app.

In Experiment 4, a fine-tuned DeBERTa-v3-small reached test RMSE 0.524 (R² 0.797), and blending
it 0.75/0.25 with Ridge reached 0.515 (R² 0.804). That experiment used a single validation fold
and fixed hyperparameters, so it is reported separately.

**Q25. Does NLP actually improve prediction? Is the gain from adding context real?**
Yes. Best model per configuration:

| Configuration | Test RMSE | Test R² |
|---|---|---|
| A, context only | 0.950 | 0.333 |
| B, text only | 0.565 | 0.764 |
| C, combined | 0.555 | 0.773 |

Paired bootstrap on the test set, 2,000 resamples, with 95% confidence intervals:

| Comparison | RMSE difference | 95% CI |
|---|---|---|
| Text vs context | −0.385 | [−0.408, −0.363] |
| Combined vs text | −0.010 | [−0.014, −0.005] |

The context gain is small but its interval excludes zero, so it is statistically reliable but
practically modest. It is small because the essay already reflects most of what grade or task
would tell us.

**Q26. What is QWK, and why report it?**
Cohen's quadratically weighted kappa measures agreement between two raters on an ordinal scale.
It penalises disagreements by their squared distance and corrects for chance agreement. It is the
standard metric in automated essay scoring research, so reporting it (0.846) makes our results
comparable to that literature.

## Limitations

**Q27. Is the model biased?**
We audited test errors by gender, race/ethnicity, disability, English-learner status and economic
status. Gender, race and disability are not inputs.
- For groups of at least 100 students, MAE ranges from 0.42 to 0.48, and mean signed error from
  −0.004 to +0.10. No group is systematically under-scored.
- English learners have the largest MAE (0.479) and are slightly over-predicted (+0.07).
- Very small groups (one has n = 13) are too small for conclusions.

This is an error audit, not proof of fairness in every sense.

**Q28. Can this model generalise to other universities, schools or countries?**
Not without re-validation. It learned from U.S. students in grades 6–12, 15 argumentative
prompts, one rubric and English text. Even within this corpus, essays on prompts never seen in
training raise the error from 0.560 to 0.645 RMSE (Experiment 3, GroupKFold by prompt). That is
because part of the signal is topic vocabulary. University essays, other genres, languages or
rubrics would need new labelled data, or at least a validation study.

**Q29. What happens if a user provides incomplete information in the app?**
- The context fields are optional. "Not provided" values are imputed exactly as in training
  (median plus indicator, or the "Missing" category), and the app shows a warning.
- The essay itself is required:
  - fewer than 30 or more than 10,000 words is rejected with an error;
  - outside the training range (144–1,656 words) gives a "less reliable" warning.
- Grade must be an integer from 6 to 12, and categories must be ones the model has seen.

The same validation code is used by the command-line predictor.

**Q30. Why isn't the fine-tuned transformer used in the app?**
- **Size:** the Ridge pipeline is about 1 MB; the transformer weights are 565 MB.
- **Hardware:** Ridge runs on any CPU; the transformer is practical only with a GPU.
- **Explainability:** Ridge can be explained through its coefficients.
- **Evidence:** the transformer's evaluation is from one seed and one validation fold.

For a free cloud app and an explainable demo, Ridge is the right trade-off. We report the
transformer's gain (−0.031 RMSE, 95% CI [−0.042, −0.020]) as a research result.

**Q31. How was the transformer fine-tuned, and what went wrong at first?**
- **Model:** DeBERTa-v3-small, with attention-masked mean pooling and a linear head, trained with
  MSE loss on up to 1,024 tokens. Only 434 of 15,593 essays were truncated.
- **Training:** 3 epochs, AdamW, learning rates 2e-5 for the encoder and 5e-4 for the head,
  linear warm-up and decay, bf16 mixed precision.
- **Fitting a 6 GB GPU:** we froze the word-embedding table and used gradient checkpointing.
  Peak memory was 3.96 GB, and training took 145 minutes on an RTX 3050.
- **Selection:** the checkpoint and the blend weight were chosen on a validation fold of the
  training set.

The first runs produced NaN losses. The library loaded the weights in float16, and Adam's ε
(1e-8) rounds to zero in float16, so the first update divided by zero. The fix is standard mixed
precision: float32 master weights with bf16 autocast. A unit test now guards it.

**Q32. What are the weaknesses of the dataset?**
- One human score per essay, so label noise caps achievable accuracy.
- Rare extremes: scores 1 and 6 are only 3.9% and 3.5% of essays.
- 15 prompts, so topic and quality are entangled.
- Grade, prompt and data provider are confounded; grade is not monotonic with score.
- Missing context: economic status is missing for 22.7% of essays.
- A corrupted word-count column, which we recompute.
- Only U.S. grades 6–12, argumentative writing.

**Q33. Why are errors largest for scores 1 and 6?**
Few training examples, and squared-error regression shrinks predictions toward the mean. True 1s
are over-predicted by +0.75 on average, true 6s under-predicted by −0.63, while the middle scores
are within about ±0.3. Fine-tuning reduces this (+0.60 and −0.52) but doesn't remove it. Ordinal
or class-balanced losses are the next step.

**Q34. Does the model understand argument quality? Longer essays score higher, so should students
write more?**
Not really. It learns correlates of quality (vocabulary, connectives, length, mechanics) plus some
prompt-specific words. Length correlates strongly with score (ρ = 0.77) because developed
arguments tend to be longer, but padding an essay would not make it better, even if it raised the
prediction. These are associations, not causes, which is why we say not to use the model for
high-stakes grading.

## Engineering and next steps

**Q35. How reproducible is your work?**
- Fixed seed (42) for the split, the folds, the models and PyTorch.
- The split IDs are saved (`reports/results/split.json`).
- Pinned requirements.
- All results are saved as CSV/JSON, and the slides are generated from those files.
- A test checks that the saved model reproduces the reported test RMSE.
- One command reruns everything (`scripts/run_all.sh` / `.ps1`).
- The code is public on GitHub.

**Q36. What tests did you write?**
50 pytest tests, 47 of which run without the dataset using synthetic fixtures. They cover:
- data cleaning;
- text processing and the lower-casing regression;
- the leakage check (test-only words never enter the vocabulary);
- split reproducibility;
- training, and the save/load round trip;
- consistency between training and inference;
- input validation;
- embedding caching and cache-path stripping;
- the fine-tuning mechanics;
- reproduction of the reported metrics;
- the Streamlit pages.

**Q37. How is the app deployed, and did anything go wrong?**
On Streamlit Community Cloud, from the GitHub repository, with a lean CPU-only requirements file.
The first live prediction crashed: the saved model contained a Windows file path (the training
embedding cache), which is an invalid, over-long filename on Linux. We fixed the clean-up step,
re-saved the model (identical predictions, RMSE 0.554834), and added regression tests. Deploying
to a different OS found a bug that local testing couldn't.

**Q38. Why 5-fold CV, an 80/20 split and seed 42?**
- **5 folds:** a standard balance between estimate stability and compute. Each candidate is
  trained 5 times per grid point.
- **80/20:** leaves a 3,119-essay test set, large enough for tight bootstrap intervals.
- **Stratified by score:** both splits keep the rare 1s and 6s.
- **Seed 42:** an arbitrary but fixed value, for reproducibility.

**Q39. What would you improve with more time?**
- Evaluate the transformer properly: several seeds, a 5-fold ensemble, larger DeBERTa models.
- Add ordinal or class-balanced losses for the extremes.
- Build prompt-independent features, for example argument structure as an auxiliary training task.
- Validate on external data (the PERSUADE test release, other schools and countries).
- Report calibrated prediction intervals instead of a fixed ±0.55.
- Give feature-level feedback that tells a student what lowered the score.

**Q40. Who did which part of the project?**
*Answer truthfully from your own experience.* The repository records all commits under one
account, so it can't answer this for you. Agree beforehand on how to describe your
collaboration, and be ready to explain any slide, not only your own.

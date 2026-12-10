# Presentation speaker guide

**Deck:** `Student_Score_Prediction_Presentation.pptx` (22 slides, every slide has speaker notes)
**Presenters:** Abdallah Ahmed Alsheshtawy and Omar Gamal Albermawy
**Suggested length:** about 22 minutes plus questions (around 1 minute per slide; slides 13–16 deserve more time)

## How the slides were divided

The repository could not tell us who built which part: all 18 commits are under one GitHub account
(`abdoshsht226`), and the documentation names no individual contributions. So this guide does
**not** assign implementation credit. It only splits the *presenting* into two equal, logical
halves:

| Part | Presenter | Slides | Theme | Time |
|---|---|---|---|---|
| 1 | **Abdallah Ahmed Alsheshtawy** | 1 (shared), 2–11 | the problem, the data and the NLP: *what goes into the model* | ≈ 11 min |
| 2 | **Omar Gamal Albermawy** | 12–21, 22 (shared) | the system, experiments and results: *what came out and how we know it's true* | ≈ 11 min |

Both presenters should rehearse the whole deck. The professor may direct any question to either
of you, and you are presenting the project jointly.

> **The speaker notes in the .pptx are the full script for each slide.** This guide summarises
> them, adds the transitions and timing, and lists the questions to expect for each half.
> Open *View → Notes Page* or presenter view to see the notes while rehearsing.

---

## Part 1: Abdallah Ahmed Alsheshtawy (slides 1–11)

### Slide 1: Title (shared, 30 s)
- Abdallah introduces both presenters and the question: *can we predict a trained rater's essay
  score from the essay plus a little student context?*
- Omar adds one sentence on the roadmap: data → NLP → models → results → app.
- Abdallah: "Every number you'll see comes from our saved experiment files."

### Slide 2: Why predict student writing performance? (1 min)
- Traditional performance prediction uses tables (attendance, grades). Those describe the student,
  not the work.
- The three reasons: writing is core, scoring is expensive, data-driven feedback can scale.
- Stress **formative feedback, not replacing teachers**.
- Point at the panel: **15,593** real essays, scored **1–6**, grades **6–12**.

### Slide 3: Problem statement (1 min 15 s)
- Inputs: the essay text plus five context fields known *before* grading.
- Target: `holistic_essay_score`, an integer from 1 to 6, predicted as a continuous value and
  clipped to [1, 6]. Explain **why regression**: the scale is ordered and evenly spaced.
- The four challenges, with their numbers: extremes are rare (3.9% / 3.5%), 22.7% missing
  economic status, length correlates ρ = 0.77 (a shortcut), one score per essay (label noise).

### Slide 4: Project objectives (45 s)
- Six objectives; say that each maps to a later section. Don't read the cards word for word.

### Slide 5: Proposed solution (1 min)
- Walk the six-step workflow left to right.
- **Spend the time on A / B / C**: context only, text only, combined. This is the research
  question: *does NLP add information beyond traditional student features?*

### Slide 6: Dataset, PERSUADE 2.0 (1 min 15 s)
- Why this dataset: the only candidate with real student text, a human score and student context
  together. UCI/OULAD have no text; the Kaggle student sets are synthetic; ASAP has no student data.
- We did not merge unrelated datasets, because that would pair records of different students.
- Protected attributes are used **only for the fairness audit**, never as inputs.
- 173,266 discourse rows → 15,594 essays → 15,593 after removing 1 duplicate; split 12,474 / 3,119.

### Slide 7: Exploratory data analysis (1 min)
- The score distribution clusters on 3–4, which is why we use a stratified split and expect
  regression to the mean.
- Length vs score: ρ = 0.77, predictive but a gaming risk.
- Prompt means range from 2.40 to 4.54, a topic confound that Experiment 3 tests.

### Slide 8: Data preprocessing (1 min 15 s)
- Always give the "why". The corrupted word-count column is a good story: we checked the data
  instead of trusting it.
- **Leakage guards**: the corpus's discourse-effectiveness ratings are human quality judgements,
  so using them would leak the answer.
- Finish on the teal line: everything is inside one pipeline, refitted inside every CV fold.

### Slide 9: NLP pipeline (1 min 15 s)
- Normalise first, keeping case and punctuation because mechanics matter to raters.
- Four branches: TF-IDF, lemma TF-IDF (an **ablation**), 15 linguistic features, MiniLM embeddings.
- Be precise: **no stemming**. Bag-of-words was also compared.

### Slide 10: Feature extraction, TF-IDF (1 min 30 s)
- Explain the three formulas in plain words: frequent here, rare elsewhere; log damping;
  L2 normalisation.
- Walk the worked example: "students" is in every document, so it gets the lowest idf (1.000) and
  weight (0.373); "learn" appears only in d1, so it gets idf 1.693 and weight 0.632.
- Each essay becomes a sparse vector with 50,000 dimensions.

### Slide 11: Machine learning models (1 min)
- Dummy = the floor (RMSE 1.163); linear regression; **Ridge (the winner)**; random forest
  (overfits: 0.25 train vs 0.60 CV); gradient boosting (strongest on dense features).
- Trees ran on the dense blocks only; 50,000 sparse TF-IDF columns don't suit trees.
- DeBERTa is an extra GPU experiment with its own protocol.

**Handover (Abdallah → Omar):**
> "That's everything that goes into the system. Omar will now show how it fits together, how we
> tested it, and what the experiments actually found."

### Likely questions for Part 1 (Abdallah answers first)
1. Why is this an NLP project and not just machine learning? → see Q1 in `PROFESSOR_QA.md`
2. Why PERSUADE 2.0 rather than the UCI student dataset? → Q2
3. Isn't predicting an essay score from the essay circular? → Q4
4. What is tokenisation / lemmatisation / TF-IDF? → Q7–Q10
5. Why did stop-word removal and lemmatisation make results worse? → Q11
6. Why Ridge rather than plain linear regression? → Q14

---

## Part 2: Omar Gamal Albermawy (slides 12–22)

**Opening line:** "Thank you, Abdallah. Here is the complete system as one architecture."

### Slide 12: System architecture (1 min)
- Top row left to right, then the second row right to left: the ColumnTransformer stacks
  everything, Ridge with α = 3 predicts, and the prediction is clipped and rounded to a rubric
  level.
- **Key design point:** training and the app share one pickled pipeline (≈ 1 MB), so there is no
  train/serve mismatch, and a test checks that it reproduces the reported RMSE.

### Slide 13: Training and experimental setup (1 min 30 s)
- The fold diagram: 5-fold stratified CV on the 12,474 training essays; the test set is locked
  and used once.
- Protocol: seed 42, grid search, clipped-RMSE scorer, selection by lowest mean CV RMSE,
  GroupKFold by prompt, bootstrap with 2,000 resamples.
- Leakage prevention is where professors probe. Name the unit test that proves test-only words
  never enter the vocabulary.

### Slide 14: Evaluation metrics (1 min 15 s)
- For each metric, give the formula, the intuition and the value: MAE 0.436 · MSE 0.308 ·
  RMSE 0.555 · R² 0.773.
- RMSE was the selection metric, **chosen in advance**.
- QWK 0.846 is the standard agreement statistic in essay scoring, and 98.9% of rounded
  predictions are within ±1 point.

### Slide 15: Experimental results (2 min, the key slide)
- Read the table as a story: baseline → context barely helps (R² 0.333) → anything with text
  ≈ 0.55–0.59 RMSE → the selected Ridge C: CV 0.560, test RMSE 0.555, R² 0.773, QWK 0.846.
- **Say the honest part out loud:** gradient boosting has a marginally lower test MAE (0.433 vs
  0.436). Ridge was chosen by the pre-registered CV criterion, before the test set was used.
- Test RMSE (0.555) ≈ CV RMSE (0.560): no overfitting to the validation process.
- Experiment 4: DeBERTa gives RMSE 0.524 and the blend 0.515, but with a different protocol, so it
  is reported separately.

### Slide 16: Does NLP improve prediction? (1 min 30 s)
- R² by configuration: 0.33 (context) → 0.76 (text) → 0.77 (combined).
- Bootstrap: text vs context −0.385 [−0.408, −0.363]; combined vs text −0.010 [−0.014, −0.005],
  a small gain but the interval excludes zero.
- Shuffling the essay text costs +0.971 RMSE; shuffling any context field costs ≤ 0.036.
- Experiment 1: TF-IDF + linguistic features is best (0.570). The amber bar shows that stop-word
  removal plus lemmatisation made results **worse** (0.653 vs 0.617).

### Slide 17: Application demonstration (1 min 30 s; demo live if possible)
- The sample essay predicts 2.72 → level 3, "developing mastery", ±0.55.
- Input validation: 30–10,000 words; grade 6–12; only categories the model has seen; a warning
  outside the training length range (144–1,656 words).
- Deployment story: a Windows path stored inside the model crashed on Linux; we fixed it, re-saved
  the model with identical predictions, and added regression tests.

### Slide 18: Challenges and limitations (1 min 15 s)
- Raise them before you are asked:
  - **Scope:** it predicts a writing score, not GPA.
  - **Shortcuts:** length and prompt words can be gamed.
  - **Extremes:** true 1s are over-predicted by +0.75, true 6s under-predicted by 0.63.
  - **Unseen prompts:** CV RMSE rises from 0.560 to 0.645.
  - **Bias:** MAE is 0.42–0.48 across groups; English learners are slightly over-predicted (+0.07).
  - **Compute:** DeBERTa needs a GPU.
- Correlation, not causation: lower group averages reflect circumstances, not ability.

### Slide 19: Future improvements (1 min)
- Keep the columns apart: the **left column is done** (DeBERTa, the unseen-prompt test,
  statistical tests, deployment, 50 tests); the **right column is future work**.

### Slide 20: Conclusion (1 min)
- Three numbers: R² 0.33 → 0.77; RMSE 0.555 (QWK 0.846); 0.515 with the transformer blend.
- Five takeaways, ending on the practical value: formative feedback with a human in the loop.

### Slide 21: References (20 s)
- Don't read them out. Point to the dataset paper, TF-IDF, Sentence-BERT/MiniLM, DeBERTaV3 and
  Page (1966).

### Slide 22: Thank you / Q&A (shared)
- Omar thanks the audience and opens questions; both stand ready.
- **Q&A split:** Abdallah takes data, preprocessing, NLP and model questions; Omar takes protocol,
  metrics, results, app and limitations questions. Either can add to the other's answer.

### Likely questions for Part 2 (Omar answers first)
1. How did you prevent data leakage? → Q19 in `PROFESSOR_QA.md`
2. Did you tune on the test set? → Q20
3. Is the +0.010 gain from context real or noise? → Q25
4. Why RMSE for selection when gradient boosting had a lower MAE? → Q22
5. Why isn't the fine-tuned transformer used in the app? → Q30
6. Is the model biased? Can it generalise to other universities? → Q27, Q28

---

## Rehearsal checklist
- [ ] Run through the whole deck once, timed, including the handover at slide 12.
- [ ] Open the live app (`student-score-prediction-nlp.streamlit.app`) **5 minutes before**: free
      apps sleep and take about a minute to wake.
- [ ] Have the local app ready as a backup: `streamlit run app/Home.py`.
- [ ] Each presenter reads all of `PROFESSOR_QA.md`, not only their own half.
- [ ] Know where the numbers live: `reports/results/` (CSV/JSON) and the app's Model Performance
      page.
- [ ] If you don't know an answer, say so and explain how you would check. Never guess a number.

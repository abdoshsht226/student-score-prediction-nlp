# Student Academic Performance Prediction Using NLP and Machine Learning

Predicting students' **holistic writing scores (1–6)** from their essays and contextual student
information, using NLP (TF-IDF, linguistic features, transformer sentence embeddings) and
machine-learning regression. Built on the public **PERSUADE 2.0** corpus of 15,593 essays.

**Live demo:** https://student-score-prediction-nlp.streamlit.app  ·  **Presentation:** [slides (PDF)](presentation/Student_Score_Prediction_Presentation.pdf) · [PowerPoint](presentation/Student_Score_Prediction_Presentation.pptx)

![Python](https://img.shields.io/badge/python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Streamlit](https://img.shields.io/badge/app-Streamlit-red) ![tests](https://img.shields.io/badge/tests-50%20passed-brightgreen) ![license](https://img.shields.io/badge/code-MIT-lightgrey)

| Final model (held-out test set, n = 3,119) | MAE | RMSE | R² | QWK |
|---|---|---|---|---|
| Ridge on tabular + TF-IDF + MiniLM + linguistic features | **0.436** | **0.555** | **0.773** | **0.846** |
| *Experiment 4 (GPU):* fine-tuned DeBERTa-v3-small | 0.415 | 0.524 | 0.797 | 0.862 |
| *Experiment 4 (GPU):* blend 0.75 × DeBERTa + 0.25 × Ridge | 0.408 | 0.515 | 0.804 | 0.862 |
| Best tabular-only model (no NLP) | 0.746 | 0.950 | 0.333 | 0.501 |
| Mean baseline | 0.970 | 1.163 | 0.000 | 0.000 |

---

## 1. Project overview
This university NLP project builds an end-to-end, reproducible system that:
1. accepts numerical, categorical **and textual** student data;
2. cleans the data and extracts text features with several NLP techniques;
3. trains and tunes baseline, linear, tree-ensemble and NLP-based regressors;
4. measures how much NLP adds beyond traditional student features;
5. explains predictions, analyses errors and audits fairness;
6. serves predictions and all analysis charts through a five-page **Streamlit** application.

## 2. Problem statement
Given a student's essay and the information known about the student before grading (grade,
writing task, prompt, English-learner status, economic disadvantage), **predict the holistic score
a trained rater would assign**. This is a regression problem: the 1–6 score is ordinal with equal
spacing, so distance-based errors (MAE/RMSE) are meaningful.

## 3. Project objectives
* Select a public dataset with **genuine** student text, scores and student context ([DATASET.md](DATASET.md)).
* Implement and **compare** justified NLP representations.
* Compare three configurations: **A** tabular only, **B** text only, **C** combined.
* Evaluate with MAE, MSE, RMSE, R² (+ QWK), with leakage-free pipelines and a locked test set.
* Provide an interactive app, tests and academic documentation.

## 4. Research motivation
Student-performance prediction is usually done on tabular records (attendance, demographics,
prior grades), while automated essay scoring focuses on text alone. Students' own writing is the
most direct evidence of a writing skill, so this project measures how much NLP features add, and
whether context still helps once the text is known.

## 5. Dataset
**PERSUADE 2.0** — Crossley et al. (2024), *Assessing Writing* 61, 100865,
[github.com/scrosseye/persuade_corpus_2.0](https://github.com/scrosseye/persuade_corpus_2.0), **CC BY 4.0**.

* 15,593 argumentative essays (grades 6–12, 15 prompts, 2 tasks) after cleaning.
* Target `holistic_essay_score` 1–6; essays of 144–1,656 words.
* Inputs: essay text + grade, task, prompt, ELL status, economic disadvantage.
* Gender, race/ethnicity and disability are **not** inputs (used only for a fairness audit).
* Seven other candidates were evaluated and rejected (no real text, synthetic data, or no student
  context). See the comparison in [DATASET.md](DATASET.md).

The data is **not** committed; `python -m scorepred.data.acquire` downloads it.

## 6. Project architecture
```mermaid
flowchart LR
    subgraph Data
      A[acquire.py<br/>download CSV] --> B[load.py<br/>essay-level cleaning]
    end
    subgraph NLP
      C[text_cleaning.py<br/>normalise · tokenise · lemmatise]
      D[linguistic_features.py<br/>15 features + winsoriser]
      E[embeddings.py<br/>MiniLM, chunk + mean-pool, CPU/GPU]
    end
    B --> F[features.py<br/>ColumnTransformer A/B/C]
    C & D & E --> F
    F --> G[models.py<br/>Dummy · Linear · Ridge · RF · HGB]
    G --> H[train.py<br/>CV grid search · selection · checkpoints]
    H --> I[(models/final_model.joblib)]
    H --> J[evaluate.py<br/>metrics · bootstrap · importance · fairness]
    B --> K[eda.py]
    I --> L[predict.py<br/>validation + inference]
    L --> M[Streamlit app]
```
```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant P as ScorePredictor
    participant PL as Saved Pipeline
    U->>P: essay + context
    P->>P: validate (length, grade 6-12, known categories)
    P->>PL: one-row DataFrame
    PL->>PL: impute/encode · TF-IDF · linguistic · MiniLM
    PL-->>P: Ridge prediction
    P-->>U: score (clipped 1-6), rubric level, ± typical error, warnings
```

## 7. NLP techniques
| Technique | Implemented in | Purpose |
|---|---|---|
| Unicode/whitespace/quote normalisation | `nlp/text_cleaning.py` | consistent input, keeps case & punctuation |
| Regex tokenisation (keeps contractions) | `nlp/text_cleaning.py` | word units for features |
| Lower-casing | vectoriser preprocessor | merge case variants of words |
| Stop-word removal + WordNet lemmatisation | `LemmaTokenizer` | tested as an ablation (it **hurts**) |
| Bag of Words | `CountVectorizer` | baseline representation |
| TF-IDF (1–2-grams, sub-linear TF) | `TfidfVectorizer` | main lexical representation |
| Linguistic features (length, diversity, sentence stats, mechanics) | `nlp/linguistic_features.py` | interpretable writing-quality indicators |
| Transformer sentence embeddings (MiniLM-L6-v2, 180-word chunks, mean-pooled) | `nlp/embeddings.py` | semantic representation |

Mathematical intuition and pros/cons: [METHODOLOGY.md §4](METHODOLOGY.md#4-nlp-component).

## 8. Data preprocessing
Aggregate 173,266 discourse rows → essays; blank strings → missing; type fixes; drop duplicate
text; recompute word counts (the shipped column is corrupted). Inside the pipeline (fitted on
training folds only): median imputation + missing indicator, "Missing" category, one-hot
encoding (`handle_unknown="ignore"`), standard scaling, winsorising of linguistic features.
A unit test verifies that test-only words never enter the TF-IDF vocabulary.

## 9. Machine-learning algorithms
Dummy mean regressor (baseline) · Linear regression · Ridge regression · Random forest ·
Histogram gradient boosting · Ridge on sparse TF-IDF (the NLP-based regressor).

## 10. Experimental methodology
* Stratified 80/20 split (12,474 / 3,119), seed 42; the **test set is locked**.
* `GridSearchCV`, 5-fold stratified CV on the training set; selection by mean CV RMSE.
* **Exp 1:** 7 text representations with Ridge. **Exp 2:** A/B/C × 5 models (+3 sparse Ridge
  variants). **Exp 3:** generalisation to unseen prompts (GroupKFold).
* Paired bootstrap CIs, permutation importance, error and fairness analysis.

Details: [METHODOLOGY.md](METHODOLOGY.md).

## 11. Evaluation metrics
MAE, MSE, RMSE (primary), R²; supplementary quadratic weighted kappa and exact/±1 agreement on
rounded predictions.

## 12. Results and discussion
**Experiment 1 – text representations (Ridge, text only, CV RMSE):**
TF-IDF + linguistic **0.570** · embeddings + linguistic 0.594 · TF-IDF 0.617 · BoW 0.647 ·
lemmatised TF-IDF without stop words 0.653 · linguistic only 0.684 · embeddings only 0.782.

**Experiment 2 – best model per configuration (test set):**

| Config | Best model | CV RMSE | MAE | MSE | RMSE | R² | QWK |
|---|---|---|---|---|---|---|---|
| A tabular | Hist. gradient boosting | 0.951 | 0.746 | 0.902 | 0.950 | 0.333 | 0.501 |
| B text | Ridge (TF-IDF + ling) | 0.570 | 0.442 | 0.319 | 0.565 | 0.764 | 0.838 |
| **C combined** | **Ridge (tab + TF-IDF + emb + ling)** | **0.560** | **0.436** | **0.308** | **0.555** | **0.773** | **0.846** |

Full table with all 18 candidates: [PROJECT_REPORT.md §5.2](PROJECT_REPORT.md#52-experiment-2--tabular-vs-text-vs-combined)
and `reports/results/exp2_results.csv`.

![Model comparison](reports/figures/eval_01_model_comparison.png)

**Key findings**
* **NLP is essential:** text vs tabular ΔRMSE −0.385 (95 % CI [−0.408, −0.363]).
* **Context adds a little:** combined vs text ΔRMSE −0.010 (95 % CI [−0.014, −0.005]).
* Keeping function words beats stop-word removal + lemmatisation; linguistic features complement
  both TF-IDF and embeddings.
* Ridge matches or beats random forest and gradient boosting, and is faster and more interpretable.
* Test RMSE ≈ CV RMSE (no overfitting to validation); **unseen prompts** raise RMSE to 0.645.
* Errors: regression to the mean (true 1s over-predicted by 0.75, true 6s under-predicted by 0.63).
* Fairness: MAE 0.42–0.48 across groups; no group systematically under-scored.

**Experiment 4 – fine-tuning a transformer on the GPU.** DeBERTa-v3-small (encoder + mean pooling +
linear head, MSE loss, up to 1,024 tokens) was fine-tuned end-to-end for 3 epochs on an RTX 3050
(145 min). The checkpoint and the blend weight were chosen on a validation fold carved out of the
training set; the test set was used once.

| Model (test set, n = 3,119) | Trained on | Val. RMSE | MAE | MSE | RMSE | R² | QWK |
|---|---|---|---|---|---|---|---|
| Ridge C (selected by CV, deployed in the app) | 12,474 essays | 0.556 | 0.436 | 0.308 | 0.555 | 0.773 | 0.846 |
| Fine-tuned DeBERTa-v3-small | 9,979 essays | 0.518 | 0.415 | 0.275 | 0.524 | 0.797 | 0.862 |
| **Blend 0.75 × DeBERTa + 0.25 × Ridge** | — | **0.512** | **0.408** | **0.265** | **0.515** | **0.804** | **0.862** |

* Fine-tuning beats the frozen-feature Ridge model: ΔRMSE −0.031 (95 % CI [−0.042, −0.020]), even
  though it saw 20 % fewer training essays. Blending adds a further gain: ΔRMSE vs Ridge −0.040
  (95 % CI [−0.048, −0.031]).
* It reduces, but does not remove, regression to the mean (true 1s: +0.60 vs +0.75; true 6s:
  −0.52 vs −0.63).
* The app keeps the Ridge model: ~1 MB, CPU-only and explainable, versus a 565 MB transformer that
  needs a GPU to be practical.

![Fine-tuning](reports/figures/eval_09_transformer_finetuning.png)

Full discussion: [PROJECT_REPORT.md](PROJECT_REPORT.md) · notebook:
[02_experiments_and_results.ipynb](notebooks/02_experiments_and_results.ipynb).

## 13. Installation
Requires Python 3.10+ (tested on 3.12, Windows 11). About 4 GB of free disk space.

```bash
git clone https://github.com/abdoshsht226/student-score-prediction-nlp.git
cd student-score-prediction-nlp
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

# 1) PyTorch for your hardware (pick ONE)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu     # CPU only
# 2) everything else + this package
pip install -r requirements.txt
pip install -e .
```
> **Windows tip:** if you see `FileNotFoundError: [WinError 206] The filename or extension is too
> long`, create the virtual environment in a short path (e.g. `C:\venvs\sspnlp`).

## 14. How to train the model
```bash
python -m scorepred.data.acquire        # download PERSUADE 2.0 (~617 MB) + WordNet
python -m scorepred.data.load           # clean -> data/processed/essays.parquet
python -m scorepred.eda                 # EDA figures -> reports/figures/eda_*.png
python scripts/precompute_embeddings.py # optional: MiniLM cache (~1.5 min GPU / ~17 min CPU)
python -m scorepred.train               # experiments 1-3, saves models/final_model.joblib (~45 min)
python -m scorepred.evaluate            # evaluation figures + reports/results/*
python -m scorepred.finetune            # experiment 4: fine-tune DeBERTa-v3-small (CUDA GPU, ~2.5 h on RTX 3050)
pytest                                  # 50 tests
```
`python -m scorepred.train --sample 2000` runs a quick smoke test. Finished candidates are
checkpointed, so an interrupted run resumes (`--fresh` ignores checkpoints; `--n-jobs` sets
parallel workers). Everything in one go: `bash scripts/run_all.sh`, or on Windows
`powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1` (the flag applies to that run only;
Windows blocks local scripts by default). Experiment 4 (fine-tuning, ~2.5 h) runs only when a CUDA
GPU is detected; set `SKIP_FINETUNE=1` to skip it.

### Presentation
The [`presentation/`](presentation/) folder holds the course presentation by Abdallah Ahmed
Alsheshtawy, Omar Gamal Albermawy and Nour Mohammed Yahia (Tanta University, Department of
Computer and Automatic Control Engineering):

| File | Contents |
|---|---|
| [Student_Score_Prediction_Presentation.pptx](presentation/Student_Score_Prediction_Presentation.pptx) | 23 editable slides with detailed speaker notes |
| [Student_Score_Prediction_Presentation.pdf](presentation/Student_Score_Prediction_Presentation.pdf) | PDF export of the same deck |
| [PRESENTATION_SPEAKER_GUIDE.md](presentation/PRESENTATION_SPEAKER_GUIDE.md) | three-presenter slide assignments, scripts, transitions, timing (summary of `team_study_materials/THREE_PERSON_PRESENTATION_PLAN.md`) |
| [PROFESSOR_QA.md](presentation/PROFESSOR_QA.md) | 40 likely questions with answers grounded in the results |
| [PRESENTATION_CONTENT.md](presentation/PRESENTATION_CONTENT.md) | slide-by-slide text and notes |

The deck is generated from the result files, so every number on it comes from `reports/results/`:
```bash
pip install python-pptx==1.0.2 playwright==1.65.3
python scripts/capture_app_screenshots.py      # app must be running; uses the installed Microsoft Edge
python scripts/build_presentation.py           # -> presentation/*.pptx + PRESENTATION_CONTENT.md
powershell -ExecutionPolicy Bypass -File scripts/export_presentation.ps1 -Pptx presentation/Student_Score_Prediction_Presentation.pptx -Pdf presentation/Student_Score_Prediction_Presentation.pdf   # needs PowerPoint
```

### Team study materials
[`team_study_materials/`](team_study_materials/) divides the project into three technical parts
and gives each contributor a full study kit: a theory guide, a block-by-block code explanation,
22 professor questions with answers, and a self-assessment.

| Contributor | Part | Study kit |
|---|---|---|
| Abdallah Ahmed Alsheshtawy | dataset, EDA, preprocessing, splitting | [contributor_1_abdallah/](team_study_materials/contributor_1_abdallah/STUDY_GUIDE.md) |
| Omar Gamal Albermawy | NLP pipeline and feature engineering (+ Exp. 4 transformer) | [contributor_2_omar/](team_study_materials/contributor_2_omar/STUDY_GUIDE.md) |
| Nour Mohammed Yahia | models, training, evaluation, prediction, app | [contributor_3_nour/](team_study_materials/contributor_3_nour/STUDY_GUIDE.md) |

Shared documents:
- [COMPLETE_PROJECT_STUDY_GUIDE.md](team_study_materials/COMPLETE_PROJECT_STUDY_GUIDE.md): the
  whole system, with one essay traced end to end;
- [TEAM_INTEGRATION_GUIDE.md](team_study_materials/TEAM_INTEGRATION_GUIDE.md): interfaces,
  dependencies, testing, Git workflow;
- [THREE_PERSON_PRESENTATION_PLAN.md](team_study_materials/THREE_PERSON_PRESENTATION_PLAN.md):
  who presents which slide.

## 15. How to launch the application
The trained model (~1 MB) is included, so the app runs without retraining:
```bash
streamlit run app/Home.py
```
Pages: **Home** (problem & workflow) · **Student Prediction** (form, validated inputs, score +
interpretation) · **Data Exploration** (all 8 EDA charts with interpretations) · **Model Performance**
(tables, charts, errors, fairness, fine-tuned transformer) · **About the Project**.
The first prediction downloads the MiniLM encoder (~90 MB) from Hugging Face.

Command-line prediction:
```bash
python -m scorepred.predict --text-file my_essay.txt --grade 10 --task Independent --prompt "Distance learning"
```

### Deploying online (Streamlit Community Cloud, free)
The app is deployed at **https://student-score-prediction-nlp.streamlit.app**. To deploy your own copy:
The repository is ready to deploy as is. `app/requirements.txt` is a lean runtime file with
CPU-only PyTorch, which Community Cloud uses in preference to the root `requirements.txt`.
1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns
   the repository.
2. **Create app** → *Deploy a public app from GitHub*. Set the repository to
   `abdoshsht226/student-score-prediction-nlp`, the branch to `main` and the main file path to
   `app/Home.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Click **Deploy**. The first build takes a few minutes, and the first prediction downloads the
   MiniLM encoder (~90 MB).

Notes: the deployed app uses the Ridge model, not the GPU-only fine-tuned transformer. Free apps
go to sleep when unused and take about a minute to wake. A public app is visible to anyone with
the link, and text typed into it is processed on Streamlit's servers, so don't paste essays that
contain personal information.

## 16. Repository structure
```
student-score-prediction-nlp/
├── app/                       # Streamlit application
│   ├── Home.py                #   page 1 (entry point)
│   ├── common.py              #   shared, cached model loading
│   ├── requirements.txt       #   lean runtime deps for Streamlit Cloud (CPU-only PyTorch)
│   └── pages/                 #   Prediction · Data Exploration · Performance · About
├── config/config.yaml         # seeds, paths, feature lists, hyper-parameters
├── data/README.md             # data is downloaded here (git-ignored)
├── models/                    # final_model.joblib + model_metadata.json
├── notebooks/                 # 01 EDA · 02 results (executed)
├── presentation/              # slides (.pptx, .pdf), speaker guide, professor Q&A
├── team_study_materials/       # three-contributor study guides, integration guide, presentation plan
├── reports/
│   ├── figures/               # EDA + evaluation figures
│   └── results/               # CSV/JSON results (machine-readable)
├── scripts/                   # embeddings cache, notebooks, run_all, tables, presentation build
├── src/scorepred/
│   ├── data/acquire.py, load.py
│   ├── nlp/text_cleaning.py, linguistic_features.py, embeddings.py
│   ├── features.py  models.py  metrics.py
│   ├── train.py  evaluate.py  eda.py  predict.py
│   ├── finetune.py            #   experiment 4: transformer fine-tuning (GPU)
│   ├── plotting.py  config.py
├── tests/                     # pytest suite (50 tests)
├── DATASET.md  METHODOLOGY.md  PROJECT_REPORT.md  MODEL_CARD.md  DEFENSE_GUIDE.md
├── CONTRIBUTING.md  LICENSE  requirements.txt  pyproject.toml
```

## 17. Limitations
Writing score ≠ overall academic performance · length/prompt shortcuts · regression to the mean
at scores 1 and 6 · ~15 % higher error on unseen prompts · grade/prompt/state confounding ·
the deployed Ridge uses frozen embeddings (the better fine-tuned transformer is 565 MB and GPU-bound;
one seed, one validation fold) · single human score per essay (label noise) · small
demographic groups · not for high-stakes use. See [MODEL_CARD.md](MODEL_CARD.md).

## 18. Future improvements
Larger transformers (DeBERTa-v3-base/large), more epochs and k-fold ensembles of the fine-tuned
model · ordinal / class-balanced losses · prompt-independent
argument-structure features · external validation on the PERSUADE 2.0 test release · conformal
prediction intervals · feature-level feedback for students.

## 19. Tests
`pytest -m "not slow"` (47 fast unit tests, synthetic fixtures, no dataset needed) and `pytest`
(50 tests incl. real MiniLM, reproduction of reported test metrics and Streamlit page tests).
Covered: data loading/cleaning, text processing, linguistic features, leakage, lower-casing
regression, split reproducibility, training, save/load round-trip, train-vs-inference
consistency, input validation, embedding caching, app start-up and end-to-end prediction, and the
fine-tuning mechanics (length-grouped batching, padding-invariant pooling, fp32 master weights,
frozen embeddings, best-checkpoint restore, validation fold, blend weight).

## 20. References
* Crossley, S. A., et al. (2024). A large-scale corpus for assessing written argumentation:
  PERSUADE 2.0. *Assessing Writing, 61*, 100865. https://doi.org/10.1016/j.asw.2024.100865
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT. *EMNLP-IJCNLP*. https://doi.org/10.18653/v1/D19-1410
* Wang, W., et al. (2020). MiniLM. *NeurIPS 33*.
* Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval.
  https://doi.org/10.1016/0306-4573(88)90021-0
* Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression. *Technometrics, 12*(1).
* Breiman, L. (2001). Random forests. https://doi.org/10.1023/A:1010933404324
* Friedman, J. H. (2001). Gradient boosting machine. https://doi.org/10.1214/aos/1013203451
* Cohen, J. (1968). Weighted kappa. https://doi.org/10.1037/h0026256
* Pedregosa, F., et al. (2011). Scikit-learn. *JMLR 12*.
* Page, E. B. (1966); Attali & Burstein (2006); Taghipour & Ng (2016); Mitchell et al. (2019) —
  full list in [PROJECT_REPORT.md](PROJECT_REPORT.md#references).

---
Code: MIT licence. Data and derived results: CC BY 4.0, © the PERSUADE 2.0 authors. This is a
research prototype — **not** for grading real students.

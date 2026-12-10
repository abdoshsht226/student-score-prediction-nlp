# Methodology

This document explains *what* was done, *why*, and *how it prevents common mistakes*
(data leakage, test-set over-use, unjustified NLP). Results are in
[PROJECT_REPORT.md](PROJECT_REPORT.md).

## 1. Problem formulation

* **Unit of analysis:** one essay written by one student.
* **Target:** `holistic_essay_score` ∈ {1,…,6}, assigned by trained raters using an SAT-style
  holistic rubric.
* **Task type:** *regression*. The score is ordinal with equally spaced, meaningful levels, so
  predicting a continuous value and measuring distance-based error (MAE/RMSE) respects the
  ordering — a classifier would treat "predicting 2 for a 6" the same as "predicting 5 for a 6".
  Predictions are clipped to [1, 6]; for rubric interpretation they are rounded.
* **Inputs available at prediction time:** the essay plus the student/assignment context
  (grade, task, prompt, ELL status, economic disadvantage). Nothing produced *by the scoring
  process* (e.g. discourse-effectiveness annotations) is used → no target leakage.

## 2. Overall pipeline

```mermaid
flowchart TD
    R[Raw CSV<br/>173,266 discourse rows] --> L[load.py: aggregate to essays,<br/>fix blanks/types, dedupe → 15,593]
    L --> S{Stratified split 80/20<br/>seed 42}
    S -->|12,474| TR[Training set]
    S -->|3,119| TE[(Test set — locked)]
    TR --> CV[5-fold stratified CV<br/>GridSearchCV]
    subgraph Pipeline [sklearn Pipeline, refit inside every fold]
      CT[ColumnTransformer] --> M[Regressor]
      CT --- NUM[grade: median impute + indicator + scale]
      CT --- CAT[task/prompt/ELL/econ: 'Missing' impute + one-hot]
      CT --- TXT[text: BoW / TF-IDF / lemma TF-IDF / linguistic / MiniLM]
    end
    CV --> Pipeline
    CV --> SEL[Select lowest mean CV RMSE]
    SEL --> FIT[Refit on full training set]
    FIT --> EV[Evaluate once on test set]
    FIT --> SAVE[models/final_model.joblib → app]
```

## 3. Data preprocessing

| Step | Where | Why |
|---|---|---|
| Aggregate discourse rows to essays | `data/load.py` | the target and inputs are essay-level |
| Strip whitespace, blank → missing | `data/load.py` | `" "` is not a real ELL category |
| Type conversion (grade → float, score → int) | `data/load.py` | correct encoders/imputers downstream |
| Drop duplicate texts / invalid scores | `data/load.py` | duplicates could straddle train/test (leakage) |
| Recompute word counts | `data/load.py` | the shipped column is corrupted |
| Median imputation + missing-indicator (grade) | pipeline | missingness itself is informative (e.g. one provider has no grade) |
| Constant "Missing" category (categoricals) | pipeline | keeps rows; lets the model learn a missing effect |
| One-hot encoding, `handle_unknown="ignore"` | pipeline | nominal variables; unseen prompts at inference are handled safely |
| Standard scaling | pipeline | needed for Ridge/linear models to penalise coefficients fairly |
| Winsorising linguistic features at 1st/99th pct | pipeline | robust to rare extreme essays without deleting test rows |

Row-level cleaning (steps 1–5) uses no statistics of the data, so doing it before the split cannot
leak information. **Every step that learns a statistic** (medians, categories, vocabularies, IDF
weights, quantiles, means/SDs) is inside the scikit-learn `Pipeline` and is therefore fitted **only
on the training folds** in CV and only on the training set for the final model. A unit test
(`tests/test_features_and_leakage.py`) checks that a word appearing only in test essays never
enters the TF-IDF vocabulary.

**Feature selection.** Protected attributes are excluded *a priori* (ethics, not statistics).
For TF-IDF, document-frequency thresholds (`min_df=3`, `max_df=0.9`, max 50k features) remove
very rare and near-ubiquitous terms; Ridge's L2 penalty then handles the remaining
high-dimensional space. We did not run univariate feature selection because, inside CV, the L2
penalty does the same job more smoothly.

## 4. NLP component

### 4.1 Text normalisation and tokenisation (`nlp/text_cleaning.py`)
* Unicode NFKC, curly-quote/dash/whitespace unification, collapse blank lines.
* Regex tokeniser `[A-Za-z]+('[A-Za-z]+)?` keeps contractions (*don't*) as one token.
* **Deliberately mild.** In essay scoring, punctuation, capitalisation and function words are
  *signals* of writing quality (mechanics, syntax). Removing them by default would throw away
  information. Lower-casing is applied inside the vectorisers (word identity), while the
  linguistic features look at the original casing (e.g. lower-case "i").

### 4.2 Representations compared (Experiment 1)

| Representation | What it does | Pros | Cons |
|---|---|---|---|
| **Bag of Words** (`CountVectorizer`, min_df=3, 20k terms) | counts of each word | simple, interpretable baseline | long essays get large counts; common words dominate |
| **TF-IDF** (1–2-grams, sublinear TF, min_df=3, max_df=0.9, 50k terms) | weights term *t* in document *d* by `(1+log tf) · log((1+N)/(1+df)) + 1`, then L2-normalises | down-weights ubiquitous words, captures short phrases (*"in conclusion"*, *"for example"*) | no word order beyond bigrams, no synonyms; vocabulary is topic-specific |
| **TF-IDF + stop-word removal + lemmatisation** | removes sklearn's English stop list, WordNet lemmatiser (noun then verb) | smaller vocabulary, merges inflections | removes function-word style signal and verb-form errors (*"he go"* vs *"he goes"*) that raters penalise |
| **Linguistic features** (15) | length, sentences, paragraphs, sentence-length mean/SD, word length, % long words, type-token ratio, Guiraud's index, stop-word ratio, commas/sentence, punctuation/word, % capitalised sentences, lower-case-"i" rate | interpretable, grounded in writing research, prompt-independent | hand-crafted; partial; length is gameable |
| **Sentence embeddings** (`all-MiniLM-L6-v2`, 384-d) | pretrained transformer; essay split into 180-word chunks (fits the 256 word-piece limit), chunk vectors mean-pooled and L2-normalised | captures semantics, paraphrase, discourse coherence beyond exact words; no training needed | black-box; truncation/averaging loses order; CPU cost; not fine-tuned for scoring |

**Mathematical intuition.**
* *TF-IDF:* a word is important for a document if it is frequent **in that document** (tf) but
  rare **across documents** (idf). Sub-linear tf (`1 + log tf`) stops long essays from
  dominating through repetition.
* *Ridge on TF-IDF:* ŷ = w·x + b with loss `‖y − Xw‖² + α‖w‖²`. With 50k features and 12k
  essays, ordinary least squares is under-determined; the α‖w‖² term shrinks weights and makes
  the solution unique and stable.
* *Lexical diversity:* type-token ratio `V/N` falls mechanically as essays get longer;
  Guiraud's index `V/√N` partially corrects for length. Our EDA confirms TTR correlates
  *negatively* with score (ρ = −0.56) only because good essays are longer, while Guiraud
  correlates positively (ρ = +0.38).
* *Sentence embeddings:* a transformer maps text to a vector where semantically similar texts
  are close (cosine similarity). A linear model on top learns which directions in that space
  correspond to higher-quality writing.

**Why not more techniques?** Word2Vec/GloVe averages are dominated by sentence embeddings for
document-level semantics; fine-tuning a transformer is the state of the art for automated essay scoring and is
tested separately in Experiment 4 (GPU). Stemming was
not added alongside lemmatisation because they address the same issue.

### 4.3 Leakage note on embeddings
The MiniLM encoder is **pretrained and frozen**: it has no parameters fitted on our data. Computing
embeddings for all essays once (`scripts/precompute_embeddings.py`) and caching them is therefore
equivalent to computing them fold by fold; it cannot transmit test information. The cache is keyed
by a hash of the text and is only a speed-up — the deployed model recomputes embeddings on the fly.

## 5. Experimental design

### Experiment 1 – Which text representation works best?
Configuration **B (text only)** with **Ridge** (α tuned ∈ {0.1 … 100}) for: BoW, TF-IDF,
lemmatised TF-IDF, linguistic features, embeddings, TF-IDF + linguistic, embeddings + linguistic.
Ridge is used for all of them so that differences come from the representation, not the model.

### Experiment 2 – Does NLP add information beyond tabular features?
Three configurations × five model families:

| Config | Features | Dimensionality |
|---|---|---|
| **A** tabular | grade (+missing flag), task, prompt, ELL, economic (one-hot) | ≈ 27 |
| **B** text | MiniLM embeddings + 15 linguistic features | 399 |
| **C** combined | A + B | ≈ 426 |

Models: **Dummy (mean)** — the no-skill baseline; **Linear regression** — unregularised
reference; **Ridge** — regularised linear; **Random forest** — bagged trees capturing
non-linearities/interactions; **Histogram gradient boosting** — boosted trees, typically the
strongest tabular learner. Dense features are used so every model family can run on every
configuration. Three extra sparse rows run Ridge on **TF-IDF + linguistic** (B), **tabular +
TF-IDF + linguistic** (C), and **tabular + TF-IDF + embeddings + linguistic** (C).

Hyper-parameter grids (5-fold CV each):

| Model | Grid |
|---|---|
| Ridge | α ∈ {0.1, 0.3, 1, 3, 10, 30, 100} |
| Random forest (300 trees) | max_features ∈ {0.33, √p}; min_samples_leaf ∈ {2, 5} |
| HistGradientBoosting (≤600 iters, early stopping) | learning_rate ∈ {0.03, 0.1}; max_leaf_nodes ∈ {15, 31}; l2 ∈ {0, 1} |

### Experiment 3 – Generalisation to unseen prompts
Random CV mixes essays of the same prompt in train and validation folds, so a model can partly
memorise prompt-specific vocabulary. For the best model of each configuration we also run
**GroupKFold(5) by prompt** on the training set: the validation prompts are never seen in
training. A large gap would show the model is learning topic rather than writing quality.

### Experiment 4 – Does fine-tuning a transformer beat frozen features? (GPU)
`python -m scorepred.finetune` fine-tunes `microsoft/deberta-v3-small` end-to-end:

* **Architecture:** encoder → attention-masked mean pooling over tokens → linear head → one
  score; MSE loss. The head's bias starts at the mean training score.
* **Intuition:** unlike TF-IDF (word counts, no order) and frozen MiniLM (general-purpose
  meaning), back-propagating the scoring error through every encoder layer lets the model learn
  representations of *what raters reward*: organisation, argument development, word order and
  grammar in context. DeBERTa's disentangled attention encodes content and relative position
  separately, which suits long, structured texts.
* **Input:** up to 1,024 tokens (97 % of essays fit). Batches group essays of similar length
  to minimise padding.
* **Protocol:** same train/test split. Fold 0 of the same seeded 5-fold CV is held out of the
  training set as a **validation fold**, used to pick the checkpoint (evaluated every half epoch)
  and the blend weight with the Ridge model (refitted without that fold). Hyperparameters were
  fixed in advance (`config.yaml → finetune`). The test set is predicted once.
* **Fitting a 6 GB GPU:** bf16 mixed precision with fp32 master weights (fp16 weights make
  Adam's ε underflow and produce NaN), a frozen word-embedding table (98M of 141M parameters)
  and gradient checkpointing; dropout off, as is common for transformer regression.
* **Limits of the comparison:** one seed and one validation fold, rather than 5-fold CV, because
  of the ~2.5 h cost per run; the transformer trains on 80 % of the data Ridge sees.

### Model selection and test protocol
1. Selection criterion: **lowest mean 5-fold CV RMSE** in Experiment 2 (RMSE penalises large
   mistakes, which matter most for a 1–6 scale).
2. The selected pipeline (refit on all 12,474 training essays) is evaluated **once** on the
   3,119 test essays.
3. Test metrics of the other candidates are also reported, clearly labelled, but were never
   used for any decision.
4. Fixed seed 42 for the split, CV folds, models and PyTorch.

## 6. Evaluation metrics

| Metric | Formula | Interpretation here |
|---|---|---|
| MAE | mean \|y − ŷ\| | average distance from the human score in rubric points |
| MSE | mean (y − ŷ)² | penalises large errors quadratically (training loss of linear models) |
| RMSE | √MSE | same unit as the score; primary selection metric |
| R² | 1 − SS_res/SS_tot | share of score variance explained vs. predicting the mean |
| QWK *(supplementary)* | Cohen's quadratically-weighted κ on rounded predictions | standard agreement statistic in essay scoring; comparable to human–human agreement |
| Exact / ±1 accuracy *(supplementary)* | share of rounded predictions equal / within one point | intuitive for teachers |

**Statistical comparison.** To judge whether NLP *really* helps, we use a **paired bootstrap**
(2,000 resamples of the test essays) of the RMSE difference between configurations, reporting
95 % confidence intervals. A CI excluding 0 indicates the improvement is not an artefact of the
particular test sample.

## 7. Explanation and error analysis
* **Permutation importance** on the test set: shuffle one raw input column at a time and
  measure the RMSE increase — model-agnostic and works with the whole pipeline.
* **Ridge coefficients** of the TF-IDF + linguistic model: which n-grams/features push scores up
  or down.
* Errors by true score (regression toward the mean), by prompt, and the 20 largest errors.
* **Fairness audit:** MAE and mean signed error by gender, race/ethnicity, disability, ELL and
  economic status — attributes the model never sees (except ELL/economic), to detect systematic
  over/under-prediction.

## 8. Correlation vs. causation
All findings are associations in observational data. For example, ELL students score lower on
average, but ELL status does not *cause* weaker writing; it is a marker of language exposure and
of structural factors. Likewise, length predicts score because developed arguments need space —
padding an essay would not improve its true quality even if the model rewarded it.

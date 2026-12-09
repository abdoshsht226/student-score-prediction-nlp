# Dataset: selection, description and acquisition

## 1. Requirements used to judge candidate datasets

The course project asks for student-performance prediction with a **real NLP component**. A
suitable dataset therefore had to provide:

1. a numeric **academic score** usable as a regression target;
2. **genuine natural-language text written by the students** (not generated, not canned tags);
3. additional **tabular student / context information** so text vs. tabular can be compared;
4. enough records (thousands) for cross-validation and a held-out test set;
5. a licence that permits academic reuse, plus an authoritative, citable source.

## 2. Candidate comparison

| # | Dataset (source) | Size | Target | Real student text? | Tabular context | Licence | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | **PERSUADE 2.0** – Crossley et al. 2024 ([GitHub](https://github.com/scrosseye/persuade_corpus_2.0)) | 25k+ essays in total; 15,594 in the training release | Holistic essay score 1–6 (trained raters, SAT-style rubric) | **Yes** – full argumentative essays, grades 6–12 | Grade, task, prompt, ELL status, economic disadvantage, disability, gender, race/ethnicity, state | **CC BY 4.0** | ✅ **Selected** |
| 2 | ELLIPSE corpus – Crossley et al. 2023 ([GitHub](https://github.com/scrosseye/ELLIPSE-Corpus)) | 6,482 essays | Holistic + 6 analytic proficiency scores | Yes | Limited demographics; **only English-language learners** | CC BY 4.0 | Good runner-up, but smaller and restricted to one sub-population |
| 3 | UCI Student Performance – Cortez & Silva 2008 ([UCI #320](https://archive.ics.uci.edu/dataset/320/student+performance), DOI 10.24432/C5TG7T) | 649 (Portuguese) + 395 (maths) students | Final grade G3 (0–20) | **No** | 30 socio-demographic / school attributes; G1, G2 cause target leakage | Open (UCI) | ❌ No text → no NLP; very small |
| 4 | Open University Learning Analytics Dataset – Kuzilek et al. 2017 ([UCI #349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), DOI 10.24432/C5KK69) | 32,593 students | Assessment scores / final result | **No** (click-stream logs) | Rich demographics + VLE activity | Open (UCI) | ❌ No text |
| 5 | Kaggle "Students Performance in Exams" (spscientist) | 1,000 | Maths/reading/writing scores | No | 5 categorical columns | Kaggle | ❌ Widely described as *fictional/generated* data; no text |
| 6 | Kaggle "Student Performance Factors" (lainguyn123) | 6,607 | Exam score | No | Study hours, attendance, sleep … | Kaggle | ❌ Described as synthetic; no text |
| 7 | ASAP Automated Essay Scoring (Hewlett Foundation, Kaggle 2012) | ~13k essays, 8 prompts | Essay scores (prompt-specific scales) | Yes | **None** (no student information) | Competition terms | ❌ Cannot run the tabular / combined configurations |
| 8 | Cleanlab "student-grades" (Hugging Face) | small | Letter grade | "notes" column holds short canned tags | 3 exam scores | — | ❌ Not meaningful natural language |

**Integration of two datasets was considered and rejected**: none of the tabular datasets
shares student identifiers with a text dataset, so joining them would mean pairing records of
*different* students — that would create fabricated observations.

**Synthetic text was not used anywhere.** The only invented text in the repository is (a) the
sample essay in the Streamlit demo, labelled as written for the demo, and (b) randomly generated
word sequences used as unit-test fixtures in `tests/conftest.py`. Neither is used for training or
evaluation.

### Why PERSUADE 2.0

* It is the only candidate with **real student writing + a human-assigned score + student
  context** for the same individuals.
* The target is a genuine academic-performance measure: a standardised writing assessment
  scored by trained raters with a published rubric.
* Size (15.6k essays) supports 5-fold CV, hyper-parameter tuning and a 3.1k-essay test set.
* Published in a peer-reviewed journal; permissive **CC BY 4.0** licence.
* It allows a clean experiment of *tabular vs. text vs. combined* features.

**Honest framing:** the target is a *writing* score. It is one important facet of academic
performance, not overall GPA. Because the essay is the very thing that was graded, text features
are expected to be strong; the interesting questions are *how much* each NLP representation
captures, and whether student context still adds information once the text is known.

## 3. Description of the data used

* File: `persuade_corpus_2.0_train.csv` (616,894,963 bytes, published 2024-11-14).
* The CSV has one row per **discourse element** (173,266 rows); essay-level fields repeat on every
  row. We aggregate to **15,594 essays** and drop 1 exact duplicate essay text → **15,593 essays**.
* The separate password-protected "test" release of PERSUADE 2.0 is **not** used; our own
  stratified 80/20 split of the 15,593 essays provides the held-out test set (3,119 essays).

| Column | Role in this project | Notes |
|---|---|---|
| `full_text` | **Text input** | 144–1,656 words (median 384) |
| `holistic_essay_score` | **Target** (1–6) | 3 and 4 most common; 1 and 6 rare (~4% each) |
| `grade_level` | Tabular input (numeric) | 6, 8, 9, 10, 11, 12; 4.5% missing |
| `task` | Tabular input | Independent / Text dependent |
| `prompt_name` | Tabular input | 15 prompts |
| `ell_status` | Tabular input | Yes/No; 5.1% missing (incl. blank strings) |
| `economically_disadvantaged` | Tabular input | 22.7% missing |
| `gender`, `race_ethnicity`, `student_disability_status` | **Fairness audit only** | Never given to the model |
| `provider` | Not used | Data-collection source (state); confounded with grade/prompt |
| discourse / effectiveness annotations | **Not used** | Human quality judgements of the essay → would leak the target and are unavailable for new essays |
| `essay_word_count` | **Not used** | Found to be corrupted (e.g. 14,714 listed vs 355 actual words); recomputed from text |

## 4. Data-quality issues found and how they were handled

| Issue | Evidence | Handling |
|---|---|---|
| Discourse-level duplication | 173,266 rows for 15,594 essays | aggregate by `essay_id_comp` |
| Duplicate essay text | 1 pair identical after whitespace normalisation | drop duplicate |
| Blank strings as values | `ell_status == " "` (75 essays) | converted to missing |
| Missing values | grade 4.5%, ELL 5.1%, economic 22.7% | imputed inside the pipeline (median / "Missing" category + missing-indicator) |
| Corrupted word counts | `essay_word_count` up to 14,714 | column dropped; counts recomputed |
| Length outliers | a few very long essays | features are log-transformed and winsorised at training-set 1st/99th percentiles; no rows dropped from the test set |
| Class imbalance in target | 1s and 6s ≈ 4% each | stratified split/CV; errors analysed per score level |

## 5. Acquisition (reproducible)

```bash
python -m scorepred.data.acquire   # downloads the CSV from the authors' Google Drive link and WordNet
python -m scorepred.data.load      # builds data/processed/essays.parquet
```

The downloader checks the file size and prints its SHA-256. If the automatic download fails
(e.g. Google Drive quota), download **Training set** manually from the links in
<https://github.com/scrosseye/persuade_corpus_2.0> and save it as
`data/raw/persuade_corpus_2.0_train.csv`. The data folder can be relocated with the
`SCOREPRED_DATA_DIR` environment variable.

The raw data is **not committed** to this repository (size, and to direct users to the
authoritative source).

## 6. Citation and licence

> Crossley, S. A., Baffour, P., Tian, Y., Franklin, A., Benner, M., & Boser, U. (2024).
> A large-scale corpus for assessing written argumentation: PERSUADE 2.0.
> *Assessing Writing, 61*, 100865. https://doi.org/10.1016/j.asw.2024.100865

Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Derived figures
and result tables in `reports/` are shared under the same licence with this attribution.

## 7. Ethical notes

* Data is de-identified by the providers; no names or free identifiers are used.
* Protected attributes are excluded from model inputs and used only to measure whether errors
  differ between groups (see `reports/results/fairness_audit.csv`).
* ELL status and economic disadvantage are used as inputs because they are standard
  educational-context variables; the documentation stresses that their associations with scores
  are **not causal** and reflect structural factors.

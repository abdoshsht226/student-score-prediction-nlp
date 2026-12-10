# Presentation speaker guide

**Deck:** `Student_Score_Prediction_Presentation.pptx` (23 slides, every slide has speaker notes
naming its presenter).
**Presenters:** Abdallah Ahmed Alsheshtawy, Omar Gamal Albermawy, Nour Mohammed Yahia
**Length:** about 25 minutes plus questions.

Each person presents the technical part they own and study in depth. The full plan, with the
table of main points and transitions for every slide, is in
[`team_study_materials/THREE_PERSON_PRESENTATION_PLAN.md`](../team_study_materials/THREE_PERSON_PRESENTATION_PLAN.md).
Each presenter's detailed script is in section I of their study guide.

| Part | Presenter | Slides | Topic | Time | Script |
|---|---|---|---|---|---|
| 1 | **Abdallah** | 1 (opens), 2–8 | problem, objectives, dataset, EDA, preprocessing | ≈ 8:00 | [study guide §I](../team_study_materials/contributor_1_abdallah/STUDY_GUIDE.md#i-presentation-preparation-your-slides-18--8-minutes) |
| 2 | **Omar** | 9–12 | NLP pipeline, TF-IDF, text representations (Exp. 1), architecture | ≈ 5:00 | [study guide §I](../team_study_materials/contributor_2_omar/STUDY_GUIDE.md#i-presentation-preparation) |
| 3 | **Nour** | 13–18 | models, training setup, metrics, results, NLP contribution, app demo | ≈ 8:30 | [study guide §I](../team_study_materials/contributor_3_nour/STUDY_GUIDE.md#i-presentation-preparation-your-slides-1318--830) |
| 2 | **Omar** (closing) | 19–22, 23 (leads Q&A) | limitations, future work, conclusion, references | ≈ 3:35 | same as above |

## Hand-overs (the exact lines are in the slide notes)
- **After slide 8, Abdallah → Omar:** "Now the essays are clean, but a model can't read text.
  Omar will show how we turn essays into numbers."
- **After slide 12, Omar → Nour:** "That's what the model receives: one matrix of 50,424 numbers
  per essay. Nour will show how we trained and evaluated the models."
- **After slide 18, Nour → Omar:** "Omar will close with what the model cannot do and what comes
  next."

## Q&A routing
| Topic | First | Backup |
|---|---|---|
| dataset choice, cleaning, missing values, EDA, split | Abdallah | Nour |
| tokenisation, TF-IDF maths, embeddings, linguistic features, transformer fine-tuning | Omar | Abdallah |
| models, tuning, CV, metrics, bootstrap, results, fairness, app, deployment | Nour | Omar |

Prepared questions:
- 22 per person, in each `team_study_materials/contributor_*/PROFESSOR_QA.md`;
- 40 project-wide, in [`PROFESSOR_QA.md`](PROFESSOR_QA.md).

## Rehearsal checklist
- [ ] Each presenter: their block three times, timed, using the notes.
- [ ] Together: one full run with all three hand-overs, then a 15-minute mock Q&A using the
      *other* parts' question files.
- [ ] Open the live app (`student-score-prediction-nlp.streamlit.app`) 5 minutes before; have
      `streamlit run app/Home.py` ready as a backup. Nour drives the demo.
- [ ] Never guess a number: the results are in `reports/results/` and on the app's Model
      Performance page.

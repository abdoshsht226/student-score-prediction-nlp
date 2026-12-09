"""Streamlit entry point:  streamlit run app/Home.py"""
import streamlit as st

from common import page_setup, read_json

page_setup("Home")
st.title("📝 Student Academic Performance Prediction with NLP")
st.caption("Predicting students' holistic writing scores from their essays and context, "
           "using natural language processing and machine learning.")

meta = read_json("final_model.json")
if meta:
    c1, c2, c3, c4 = st.columns(4)
    m = meta["test_metrics"]
    c1.metric("Essays in corpus", f"{meta['n_train'] + meta['n_test']:,}")
    c2.metric("Test RMSE", f"{m['RMSE']:.3f}")
    c3.metric("Test R²", f"{m['R2']:.3f}")
    c4.metric("Test QWK", f"{m['QWK']:.3f}")

st.header("The prediction problem")
st.markdown("""
Writing is one of the most important—and most expensive to assess—academic skills. In the
**PERSUADE 2.0** corpus, trained raters scored more than 15,000 argumentative essays written by
U.S. students in grades 6–12 on a **holistic 1–6 scale** (SAT-style rubric).

**Goal:** given a student's essay *and* the context available before scoring (grade level,
writing task, prompt, English-learner status, economic disadvantage), predict the holistic score
the student would receive, as a regression problem.

**Research question:** do features extracted from the essay text with NLP add predictive
information beyond traditional tabular student features? We test this with three
configurations:

| Config | Inputs |
|---|---|
| **A** – tabular | grade, task, prompt, ELL status, economic disadvantage |
| **B** – text | NLP features of the essay only |
| **C** – combined | A + B |
""")

st.header("System workflow")
st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eaf2fc", color="#257de0", fontname="Helvetica", fontsize=10];
  raw [label="Raw PERSUADE 2.0 CSV
173k discourse rows"];
  clean [label="Essay-level cleaning
15,593 essays"];
  split [label="Stratified 80/20 split
(seed 42)"];
  test [label="Locked test set", shape=cylinder, fillcolor="#fde3d6", color="#f47230"];
  tab [label="Tabular: impute, scale, one-hot"];
  txt [label="Text: TF-IDF, linguistic features,
MiniLM sentence embeddings"];
  models [label="Dummy, Linear, Ridge,
Random forest, Gradient boosting"];
  cv [label="5-fold CV + grid search"];
  best [label="Best by CV RMSE"];
  app [label="Saved pipeline -> this app", fillcolor="#d6f5ee", color="#00b894"];
  raw -> clean -> split; split -> test; split -> tab; split -> txt; tab -> models; txt -> models;
  models -> cv -> best; best -> app; test -> best [label=" final report", style=dashed];
}
""")
st.markdown("""
1. **Data** – essays are aggregated from discourse-level rows, cleaned, and split once.
2. **Features** – all preprocessing is fitted on training folds only (no leakage).
3. **Models** – five model families × three configurations, tuned with cross-validation.
4. **Selection** – the lowest CV RMSE wins; the test set is used once for reporting.
5. **App** – the *same* fitted pipeline is loaded here to score new essays.

Use the sidebar to try a **Student Prediction**, inspect **Model Performance**, or read
**About the Project**.
""")
st.warning("This is a university research prototype. Predictions are statistical estimates "
           "and must not be used for high-stakes decisions about individual students.")

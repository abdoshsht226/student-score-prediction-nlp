import streamlit as st

from common import figure, page_setup, read_json

page_setup("About")
st.title("ℹ️ About the Project")
meta = read_json("final_model.json") or {}

st.header("Dataset")
st.markdown("""
**PERSUADE 2.0** (Crossley et al., 2024, *Assessing Writing* 61) – argumentative essays written by
U.S. students in grades 6–12 for 15 prompts across two tasks (independent and text-dependent),
each scored holistically from 1 to 6 by trained raters. Released under **CC BY 4.0** at
[github.com/scrosseye/persuade_corpus_2.0](https://github.com/scrosseye/persuade_corpus_2.0).
This project uses the 15,593 unique essays of the training release.

* **Target:** `holistic_essay_score` (1–6)
* **Tabular inputs:** grade level, task, prompt, ELL status, economic disadvantage
* **Text input:** the full essay
* **Not used as inputs:** gender, race/ethnicity, disability status (used only for a fairness audit)
""")

st.header("NLP techniques")
st.markdown("""
* **Normalisation & tokenisation** – Unicode NFKC, quote/whitespace normalisation, regex word tokeniser.
* **Bag of Words** (baseline) – raw term counts.
* **TF-IDF** – word uni- and bi-grams, sub-linear TF, document-frequency filtering.
* **TF-IDF + stop-word removal + WordNet lemmatisation** – tested as an ablation.
* **Linguistic features** – length, sentence statistics, lexical diversity (TTR, Guiraud), word length,
  punctuation, paragraphing, capitalisation, lower-case "i".
* **Sentence embeddings** – pretrained transformer `all-MiniLM-L6-v2`, essays split into ~180-word chunks
  and mean-pooled.
""")

st.header("Machine learning algorithms")
st.markdown("""
Dummy mean regressor (baseline) · Linear regression · Ridge regression · Random forest ·
Histogram gradient boosting. All hyper-parameters tuned with 5-fold stratified cross-validation
on the training set only.

**Experiment 4 (GPU):** DeBERTa-v3-small fine-tuned end-to-end for regression (test RMSE 0.524;
blended with Ridge 0.515). The app uses the Ridge model, which is small and runs on any CPU.
""")

st.header("Technologies")
st.markdown("Python · pandas · scikit-learn · NLTK · sentence-transformers / transformers / PyTorch (CUDA) · matplotlib · "
            "Streamlit · pytest")

st.header("Limitations")
st.markdown("""
* The target is a **writing score**, one facet of academic performance – not GPA or final exam grades.
* Strong text-length effects: longer essays tend to score higher; the model partly learns this
  association, which could be gamed.
* Prompts and grades are confounded with data providers (states); results may not transfer to other
  populations, prompts or rubrics.
* Associations are **correlational**, not causal: ELL or economic status do not *cause* lower scores.
* Embeddings truncate nothing but average chunks, which loses ordering information.
* Not validated for high-stakes use; errors differ across groups (see the fairness audit).
""")
if meta:
    st.caption(f"Model trained {meta.get('trained_at_utc', '')} · scikit-learn {meta.get('sklearn_version')} "
               f"· Python {meta.get('python_version')}")

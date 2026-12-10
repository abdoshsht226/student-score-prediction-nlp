import streamlit as st

from common import figure, page_setup, read_json

page_setup("Data Exploration")
st.title("🔍 Data Exploration")
st.markdown(
    "Exploratory analysis of the **PERSUADE 2.0** essays, computed on the **training split only** "
    "(12,474 essays), so nothing here was learned from the test set. Each chart comes with what it "
    "shows and what it meant for the modelling decisions.")

eda = read_json("eda_summary.json")
if eda and "n_train" in eda:
    st.caption(f"Training essays analysed: {eda['n_train']:,} of {eda['n_essays']:,}")

tab1, tab2, tab3 = st.tabs(["Target & data quality", "Student context", "Essay text (NLP)"])

with tab1:
    st.subheader("How are the scores distributed?")
    figure("eda_01_target_distribution.png")
    st.markdown(
        "Scores concentrate on **3 and 4** (31.7 % and 26.9 % of essays); the extremes are rare "
        "(score 1: 3.9 %, score 6: 3.5 %). **Consequence:** the train/test split is stratified by "
        "score, and a regression model is expected to pull extreme scores toward the middle.")
    st.subheader("Which information is missing?")
    figure("eda_02_missing_values.png")
    st.markdown(
        "Essay text and scores are complete. Context fields have gaps: grade level ≈ 4.5 %, "
        "English-learner status ≈ 5.1 %, economic disadvantage ≈ 22.7 %. **Consequence:** values are "
        "imputed inside the training pipeline (median / \"Missing\" category) with a missing-value "
        "indicator, because missingness itself is informative (one data provider has no grade).")

with tab2:
    st.subheader("Does student context relate to the score?")
    figure("eda_03_context_vs_score.png")
    st.markdown(
        "Yes: independent-task essays average 3.76 vs 2.95 for text-dependent ones; English "
        "learners 2.73 vs 3.40; economically disadvantaged students 3.05 vs 3.69. Grade is **not** "
        "monotonic (grade 11: 4.66, grade 10: 3.09) because grade is confounded with prompt and "
        "data provider. **Consequence:** the context-only configuration (A) is a meaningful "
        "baseline. These are associations, not causes: lower averages for some groups reflect "
        "unequal circumstances, not ability.")
    st.subheader("Do prompts differ in difficulty?")
    figure("eda_04_score_by_prompt.png")
    st.markdown(
        "Mean score ranges from 2.40 (\"A Cowboy Who Rode the Waves\") to 4.54 (\"Summer projects\"). "
        "**Consequence:** prompt is a strong context feature, and a model could partly learn topic "
        "instead of writing quality, which Experiment 3 (unseen prompts) tests.")

with tab3:
    st.subheader("Do longer essays score higher?")
    figure("eda_05_text_length.png")
    st.markdown(
        "Length is the strongest single correlate of score (Spearman ρ = 0.77 for word count). "
        "**Consequence:** length features are included, and flagged as a risk: padding an essay "
        "could raise a prediction without improving it.")
    st.subheader("How do the linguistic features relate to each other and to the score?")
    figure("eda_06_correlation_heatmap.png")
    st.markdown(
        "Length features are highly inter-correlated (multicollinearity), which favours a "
        "regularised model such as Ridge. The raw type-token ratio correlates *negatively* with "
        "score (ρ = −0.56) only because it falls as texts get longer; Guiraud's length-corrected "
        "index correlates *positively* (ρ = +0.38).")
    st.subheader("How do feature distributions differ between low, middle and high scores?")
    figure("eda_07_feature_distributions.png")
    st.markdown(
        "High-scoring essays use longer words, a richer vocabulary (higher Guiraud index), slightly "
        "longer sentences and about five paragraphs; low-scoring essays more often have few "
        "paragraphs, uncapitalised sentences and a lower-case \"i\". These mechanics are part of "
        "what raters judge, so the 15 linguistic features keep them.")
    st.subheader("Which words go with high and low scores?")
    figure("eda_08_vocabulary.png")
    st.markdown(
        "Left: the most frequent lemmas reflect the prompts (student, school, car, vote). Right: "
        "words linked to **high** scores are mostly academic vocabulary (*effectively, "
        "additionally, detrimental*), while words linked to **low** scores are mostly specific to "
        "one prompt (*cowboy, cattle, Luke*). **Consequence:** part of the vocabulary signal is "
        "topic rather than quality, a confound tested by the unseen-prompt experiment.")

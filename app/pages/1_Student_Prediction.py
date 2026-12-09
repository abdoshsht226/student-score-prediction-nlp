import streamlit as st

from common import get_predictor, page_setup
from scorepred.predict import RUBRIC, ValidationError

page_setup("Student Prediction")
st.title("🎯 Student Prediction")
st.write("Enter the student's context and essay. Optional fields can be left as *Not provided*; "
         "they are then imputed exactly as during training.")

try:
    predictor = get_predictor()
except FileNotFoundError as exc:
    st.error(f"{exc}")
    st.stop()

NP = "Not provided"
cats = predictor.categories
SAMPLE = ("Many people believe that students should be able to take classes from home through distance "
          "learning. I agree that distance learning can benefit some students, but I think most students "
          "learn better when they attend school in person. First, at school students can ask the teacher "
          "questions right away and get help when they are confused. At home, a student might wait hours "
          "for an email answer and fall behind. Second, school gives students a chance to work with "
          "classmates. Group projects teach communication and teamwork, which are important skills for "
          "any job. Finally, being at school helps students stay focused because there are fewer "
          "distractions than at home, where there are phones, television and video games. In conclusion, "
          "although distance learning is useful for students who are sick or live far away, attending "
          "classes in person is the better choice for most students because it provides support, "
          "collaboration and focus.")

with st.form("predict"):
    c1, c2 = st.columns(2)
    grade = c1.selectbox("Grade level", [NP] + list(range(6, 13)), index=5)
    task = c1.selectbox("Writing task", [NP] + cats.get("task", []), index=1)
    prompt = c1.selectbox("Prompt", [NP] + cats.get("prompt_name", []))
    ell = c2.selectbox("English language learner (ELL)", [NP] + cats.get("ell_status", []))
    econ = c2.selectbox("Economically disadvantaged", [NP] + cats.get("economically_disadvantaged", []))
    text = st.text_area("Essay text", height=280, placeholder="Paste the student's essay here…")
    use_sample = st.checkbox("Use a sample essay (written for this demo, not from the dataset)")
    submitted = st.form_submit_button("Predict score", type="primary")

if submitted:
    essay = SAMPLE if use_sample and not text.strip() else text
    record = {"full_text": essay, "grade_level": None if grade == NP else grade,
              "task": None if task == NP else task, "prompt_name": None if prompt == NP else prompt,
              "ell_status": None if ell == NP else ell,
              "economically_disadvantaged": None if econ == NP else econ}
    try:
        with st.spinner("Extracting NLP features and predicting…"):
            pred = predictor.predict(record)
    except ValidationError as exc:
        for e in exc.errors:
            st.error(e)
        st.stop()

    for w in pred.warnings:
        st.warning(w)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted score (continuous)", f"{pred.score:.2f} / 6")
    c2.metric("Nearest rubric level", pred.rounded_score)
    if pred.typical_error:
        c3.metric("Typical error (test RMSE)", f"± {pred.typical_error:.2f}")
    st.progress((pred.score - 1) / 5)

    st.subheader("Interpretation")
    lo = max(1.0, pred.score - (pred.typical_error or 0))
    hi = min(6.0, pred.score + (pred.typical_error or 0))
    st.markdown(
        f"The model estimates that a trained rater would most likely give this essay a **{pred.rounded_score}**, "
        f"which on the rubric means the writing demonstrates **{pred.rubric_level}**. "
        f"Given the model's typical error, a score between **{lo:.1f} and {hi:.1f}** is plausible.")
    st.markdown("**Rubric levels:** " + " · ".join(f"{k} = {v}" for k, v in RUBRIC.items()))
    st.caption("The prediction reflects statistical associations learned from PERSUADE 2.0 (e.g. development, "
               "vocabulary, organisation, mechanics). It is not a causal explanation and should not replace "
               "a teacher's judgement.")

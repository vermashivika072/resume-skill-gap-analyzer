import streamlit as st
import pandas as pd
import mlflow
import mlflow.sklearn
from PyPDF2 import PdfReader
import docx


st.set_page_config(
    page_title="Resume Skill Gap Analyzer",
    page_icon="📄",
    layout="wide"
)


from model import (
    detect_resume_mistakes,
    calculate_ats_score,
    load_data,
    preprocess_data,
    train_model,
    evaluate_model,
    log_model_mlflow,
    extract_features_from_text
)

# -------------------------------------------------
# MODEL TRAINING + LOADING
# -------------------------------------------------
resume_df, labels_df = load_data()
X_train, X_test, y_train, y_test = preprocess_data(resume_df, labels_df)

trained_model = train_model(X_train, y_train)
acc, prec, rec = evaluate_model(trained_model, X_test, y_test)
log_model_mlflow(trained_model, acc, prec, rec)

model_uri = "models:/skill_gap_model@production"
model = mlflow.sklearn.load_model(model_uri)

# -------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------
st.set_page_config(page_title="Resume Skill Gap Analyzer", layout="centered")

st.title("📄 Resume Skill Gap Analyzer")
with st.sidebar:
    st.header("📂 Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx"]
    )

    st.markdown("---")
    st.info("AI-powered Resume Analyzer")
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
</style>
""", unsafe_allow_html=True)



# -------------------------------------------------
# FILE UPLOADER
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Resume (PDF or DOCX)",
    type=["pdf", "docx"]
)

resume_text = ""

if uploaded_file is not None:
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            if page.extract_text():
                resume_text += page.extract_text() + "\n"

    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = docx.Document(uploaded_file)
        for para in doc.paragraphs:
            resume_text += para.text + "\n"
else:
    st.warning("⚠️ Please upload a resume to continue")
    st.stop()

# -------------------------------------------------
# TABS
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🔍 Skill Gap & Prediction",
    "📌 Resume Mistakes",
    "📊 ATS Score"
])

# -------------------------------------------------
# TAB 1: SKILL GAP + PREDICTION
# -------------------------------------------------
with tab1:
    st.subheader("🤖 Prediction Result")

    resume_features = extract_features_from_text(resume_text)

    prediction = model.predict(resume_features)[0]
    st.success("Selected ✅" if prediction == 1 else "Not Selected ❌")

    st.subheader("🔍 Skill Gap Analysis")

    job_skills = {
        'python': 1,
        'sql': 1,
        'ml': 1,
        'nlp': 1,
        'deep_learning': 1,
        'excel': 1,
        'tableau': 1,
        'power_bi': 1
    }

    candidate_skills = resume_features.iloc[0].to_dict()

    # ✅ DEFINE BOTH LISTS
    matched_skills = [
        skill for skill in job_skills
        if candidate_skills.get(skill, 0) >= job_skills[skill]
    ]

    missing_skills = [
        skill for skill in job_skills
        if candidate_skills.get(skill, 0) < job_skills[skill]
    ]

    # ✅ COLUMNS INSIDE TAB
    col1, col2 = st.columns(2)

    with col1:
        st.success("Matched Skills")
        if matched_skills:
            for s in matched_skills:
                st.write("✅", s.replace("_", " ").title())
        else:
            st.write("No matched skills")

    with col2:
        st.error("Missing Skills")
        if missing_skills:
            for s in missing_skills:
                st.write("❌", s.replace("_", " ").title())
        else:
            st.write("🎯 No Skill Gap Found")

# -------------------------------------------------
# TAB 2: RESUME MISTAKES
# -------------------------------------------------
with tab2:
    st.subheader("📌 Resume Mistakes & Improvements")

    mistakes = detect_resume_mistakes(resume_text)

    if mistakes:
        for m in mistakes:
            st.warning(m)
    else:
        st.success("🎉 No major resume issues found")

# -------------------------------------------------
# TAB 3: ATS SCORE
# -------------------------------------------------
with tab3:
    st.subheader("📊 ATS Score")

    job_keywords = [
    "python",
    "sql",
    "machine learning",
    "deep learning",
    "nlp",
    "data analysis",
    "power bi",
    "tableau"
]


    ats_score = calculate_ats_score(resume_text, job_keywords)

    st.progress(ats_score / 100)
    st.write(f"### ATS Score: {ats_score} / 100")

    if ats_score >= 80:
        st.success("🔥 Excellent Resume – High chance of shortlisting")
    elif ats_score >= 60:
        st.warning("⚠️ Good Resume – Needs keyword improvement")
    else:
        st.error("❌ Low ATS Score – Resume needs optimization")

    with st.spinner("Analyzing resume..."):
             ats_score = calculate_ats_score(resume_text, job_skills)


    st.download_button(
             label="📥 Download ATS Report",
             data=resume_text,
             file_name="resume_analysis.txt"
    )

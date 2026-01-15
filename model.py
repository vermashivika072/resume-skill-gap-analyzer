from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import mlflow
import mlflow.sklearn
import pandas as pd
from textblob import TextBlob
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9 ]', '', text)
    return text



def load_data():
    resume_df = pd.read_csv("data/resumes.csv")
    labels_df = pd.read_csv("data/labels.csv")
    return resume_df, labels_df

def preprocess_data(resume_df, labels_df):
    X = resume_df.drop("resume_id", axis=1)
    y = labels_df["selected"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    return acc, prec, rec

def log_model_mlflow(model, acc, prec, rec):
    mlflow.set_experiment("Resume Skill Gap Analyzer")
    with mlflow.start_run():
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.sklearn.log_model(model, "skill_gap_model")


from model import load_data, preprocess_data, train_model, evaluate_model, log_model_mlflow

resume_df, labels_df = load_data()
X_train, X_test, y_train, y_test = preprocess_data(resume_df, labels_df)
model = train_model(X_train, y_train)
acc, prec, rec = evaluate_model(model, X_test, y_test)
log_model_mlflow(model, acc, prec, rec)

def calculate_ats_score(resume_text, job_keywords):
    resume_text = clean_text(resume_text)

    matched = 0
    for skill in job_keywords:
        if skill.lower() in resume_text:
            matched += 1

    score = int((matched / len(job_keywords)) * 100)
    return score



def detect_resume_mistakes(resume_text):
    mistakes = []

    # Example checks
    if len(resume_text.split()) < 300:
        mistakes.append("Resume too short")

    if "@" not in resume_text:
        mistakes.append("Missing contact info")

    return mistakes

def extract_features_from_text(resume_text):
    resume_text = resume_text.lower()

    features = {
        "python": int("python" in resume_text),
        "sql": int("sql" in resume_text),
        "ml": int("machine learning" in resume_text or "ml" in resume_text),
        "nlp": int("nlp" in resume_text),
        "deep_learning": int("deep learning" in resume_text),
        "excel": int("excel" in resume_text),
        "tableau": int("tableau" in resume_text),
        "power_bi": int("power bi" in resume_text),
        "experience_years": 1,     # default (baad me improve kar sakte ho)
        "projects_count": resume_text.count("project")
    }

    return pd.DataFrame([features])

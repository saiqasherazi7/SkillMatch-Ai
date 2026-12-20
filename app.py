import os
import re
from typing import Dict, List, Tuple, Optional

import fitz
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="SkillMatch AI | Intelligent Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SKILL_WEIGHTS = {"semantic": 0.70, "skills": 0.30}

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0D9488 100%);
    padding: 1.8rem 2.2rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.4rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
}
.hero-banner h1 {
    margin: 0;
    font-size: 2.2rem;
    font-weight: 800;
    color: #FFFFFF;
}
.hero-banner p {
    margin: 0.45rem 0 0 0;
    font-size: 1.05rem;
    color: #CBD5E1;
}
.workflow-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-top: 4px solid #0D9488;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    height: 100%;
}
.workflow-card h4 {
    margin: 0 0 0.3rem 0;
    color: var(--text-color);
    font-size: 1.02rem;
    font-weight: 700;
}
.workflow-card p {
    margin: 0;
    color: var(--text-color);
    opacity: 0.85;
    font-size: 0.88rem;
}
.skill-pill-match {
    display: inline-block;
    background-color: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 3px 5px 3px 0;
}
.skill-pill-miss {
    display: inline-block;
    background-color: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 3px 5px 3px 0;
}
div[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.25);
    padding: 14px 18px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
}
div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"] {
    color: var(--text-color);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def render_skill_pills(skills: List[str], kind: str = "match") -> str:
    if not skills:
        return "None detected"
    cls = "skill-pill-match" if kind == "match" else "skill-pill-miss"
    return " ".join([f"<span class='{cls}'>{s}</span>" for s in skills])

SKILL_TERMS = [
    "python", "java", "c++", "c", "sql", "postgresql", "mysql", "excel",
    "power bi", "tableau", "pandas", "numpy", "matplotlib", "scikit-learn",
    "machine learning", "deep learning", "tensorflow", "pytorch", "nlp",
    "computer vision", "data analysis", "data visualization", "statistics",
    "html", "css", "javascript", "react", "flask", "django", "streamlit",
    "fastapi", "rest api", "api development", "git", "github", "linux",
    "docker", "aws", "azure", "communication", "teamwork", "problem solving",
    "critical thinking", "leadership", "project management", "research",
    "oop", "data structures", "algorithms", "networking", "cybersecurity",
    "prompt engineering", "generative ai", "llm", "agile"
]

SAMPLE_JD = """Junior AI / Data Analyst Intern

We are looking for an entry-level candidate with a foundation in Python, SQL,
data analysis, statistics, and machine learning. Experience with Pandas, NumPy,
scikit-learn, data visualization (Matplotlib or Power BI), and Git/GitHub is
preferred. The candidate should be able to clean datasets, explore data,
communicate findings, and work collaboratively. A relevant university project
or internship is a plus. Strong problem-solving and communication skills are
required."""

SAMPLE_CVS = {
    "Ayesha Khan — AI Project Intern (sample)": """Ayesha Khan
ayesha.khan@example.com | https://github.com | https://linkedin.com
EDUCATION: BS Artificial Intelligence, National University, 2022-2026
SKILLS: Python, SQL, Pandas, NumPy, scikit-learn, machine learning, statistics, Matplotlib, Git, GitHub, communication, teamwork, problem solving.
PROJECTS: Customer Churn Prediction using scikit-learn. Student Performance Dashboard using Pandas and Matplotlib.
EXPERIENCE: AI Research Intern, 2 months.""",
    "Bilal Ahmed — Data Analyst Student (sample)": """Bilal Ahmed
bilal.ahmed@example.com | https://github.com
EDUCATION: BS Computer Science, City University, 2023-2027
SKILLS: Excel, SQL, Power BI, data analysis, data visualization, statistics, communication, teamwork, problem solving.
PROJECTS: Sales Insights Dashboard using Excel, SQL, and Power BI.""",
    "Hamza Raza — Python Developer (sample)": """Hamza Raza
hamza.raza@example.com | https://github.com
EDUCATION: BS Software Engineering, 2022-2026
SKILLS: Python, OOP, data structures, algorithms, Flask, Django, REST API, Git, GitHub, SQL, PostgreSQL, teamwork, communication.
PROJECTS: Task Management REST API with Flask and PostgreSQL.""",
    "Mariam Noor — ML Research Student (sample)": """Mariam Noor
mariam.noor@example.com | https://linkedin.com
EDUCATION: BS Artificial Intelligence, 2023-2027
SKILLS: Python, machine learning, deep learning, TensorFlow, PyTorch, NLP, computer vision, NumPy, Pandas, statistics, research.
PROJECTS: Plant Disease Classification using TensorFlow. Text Sentiment Analysis.""",
    "Usman Ali — Business Graduate (sample)": """Usman Ali
usman.ali@example.com
EDUCATION: BBA, 2021-2025
SKILLS: Excel, communication, leadership, project management, teamwork, problem solving.
PROJECTS: Market Research Report and Student Society Event coordination."""
}

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_pdf_text(file_bytes: bytes) -> Tuple[str, Optional[str]]:
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                return "", "This PDF is password-protected."
            pages = [page.get_text("text") for page in doc]
        text = clean_text("\n".join(pages))
        if len(text) < 40:
            return text, "No usable text found (likely image-only PDF)."
        return text, None
    except Exception as exc:
        return "", f"Could not read PDF ({type(exc).__name__})."

def extract_txt_or_pdf(uploaded_file) -> Tuple[str, Optional[str]]:
    data = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".pdf"):
        return extract_pdf_text(data)
    try:
        return clean_text(data.decode("utf-8", errors="ignore")), None
    except Exception:
        return "", "Could not decode text file."

def find_skills(text: str, terms: List[str] = SKILL_TERMS) -> List[str]:
    lowered = text.lower()
    found = []
    for term in terms:
        pattern = r"(?<![a-z0-9+#])" + re.escape(term.lower()) + r"(?![a-z0-9+#])"
        if re.search(pattern, lowered):
            found.append(term)
    return sorted(set(found), key=str.lower)

def extract_candidate_details(text: str, filename: str) -> Dict[str, str]:
    emails = re.findall(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.I)
    phones = re.findall(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", text)
    urls = re.findall(r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com|[A-Z0-9.-]+\.[A-Z]{2,})/[^\s,;]+", text, re.I)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    name = filename.rsplit(".", 1)[0]
    for line in lines[:8]:
        if len(line) <= 55 and not re.search(r"@|https?://|www\.|resume|curriculum", line, re.I):
            if re.search(r"[A-Za-z]", line) and len(line.split()) <= 5:
                name = line
                break
    return {
        "name": name,
        "email": emails[0] if emails else "Not found",
        "phone": phones[0] if phones else "Not found",
        "links": ", ".join(urls[:5]) if urls else "Not found",
    }

def get_embedding_model():
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
        try:
            from sentence_transformers import SentenceTransformer
            st.session_state.embedding_model = SentenceTransformer(MODEL_NAME)
        except Exception:
            pass
    return st.session_state.embedding_model

def semantic_similarity(jd_text: str, cv_text: str) -> Tuple[float, str]:
    model = get_embedding_model()
    if model is not None:
        try:
            vectors = model.encode([jd_text, cv_text], normalize_embeddings=True)
            score = float(np.dot(vectors[0], vectors[1]))
            return max(0.0, min(1.0, score)) * 100, "Sentence-Transformer"
        except Exception:
            pass
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform([jd_text, cv_text])
        score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        return max(0.0, min(1.0, score)) * 100, "TF-IDF fallback"
    except Exception:
        return 0.0, "Fallback"

def score_candidate(jd_text: str, cv_text: str, jd_skills: List[str], cv_skills: List[str]) -> Dict:
    semantic, method = semantic_similarity(jd_text, cv_text)
    jd_set = {s.lower() for s in jd_skills}
    cv_set = {s.lower() for s in cv_skills}
    matched = sorted(jd_set & cv_set)
    missing = sorted(jd_set - cv_set)
    overlap = (len(matched) / len(jd_set) * 100) if jd_set else 0.0
    total = round(SKILL_WEIGHTS["semantic"] * semantic + SKILL_WEIGHTS["skills"] * overlap)
    return {
        "semantic": round(semantic, 1),
        "overlap": round(overlap, 1),
        "score": int(total),
        "matched": matched,
        "missing": missing,
        "method": method,
    }

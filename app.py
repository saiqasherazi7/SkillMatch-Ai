import io
import os
import re
import json
import time
from typing import Dict, List, Tuple, Optional

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------- App configuration -----------------------------
st.set_page_config(page_title="SkillMatch AI", page_icon="🎯", layout="wide")

APP_TITLE = "SkillMatch AI"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SKILL_WEIGHTS = {"semantic": 0.70, "skills": 0.30}

# Keep this list transparent and editable. Add terms as the project grows.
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
required. Bachelor's student or recent graduate in Computer Science, AI,
Data Science, or a related field."""

SAMPLE_CVS = {
    "Ayesha Khan — AI Project Intern (sample)": """Ayesha Khan
ayesha.khan@example.com | github.com/ayeshakhan | linkedin.com/in/ayeshakhan

EDUCATION
BS Artificial Intelligence, National University, 2022-2026

SKILLS
Python, SQL, Pandas, NumPy, scikit-learn, machine learning, statistics,
Matplotlib, Git, GitHub, communication, teamwork, problem solving.

PROJECTS
Customer Churn Prediction: cleaned a customer dataset, explored features,
trained classification models using scikit-learn, and evaluated results.
Student Performance Dashboard: used Pandas and Matplotlib to communicate
patterns in student performance.

EXPERIENCE
AI Research Intern, 2 months: supported dataset preparation and model testing.""",
    "Bilal Ahmed — Data Analyst Student (sample)": """Bilal Ahmed
bilal.ahmed@example.com | github.com/bilal-data

EDUCATION
BS Computer Science, City University, 2023-2027

SKILLS
Excel, SQL, Power BI, data analysis, data visualization, statistics,
communication, teamwork, problem solving.

PROJECTS
Sales Insights Dashboard: cleaned sales data with Excel and SQL and built
interactive Power BI reports. Presented findings to a student project panel.

EXPERIENCE
Data Assistant Volunteer: maintained spreadsheets for a campus society.""",
    "Hamza Raza — Python Developer (sample)": """Hamza Raza
hamza.raza@example.com | github.com/hamzaraza

EDUCATION
BS Software Engineering, 2022-2026

SKILLS
Python, OOP, data structures, algorithms, Flask, Django, REST API,
Git, GitHub, SQL, PostgreSQL, teamwork, communication.

PROJECTS
Task Management REST API: developed endpoints with Flask and PostgreSQL.
Library Management System: designed relational tables and SQL queries.

EXPERIENCE
Software Development Intern, 3 months: fixed bugs and wrote API tests.""",
    "Mariam Noor — ML Research Student (sample)": """Mariam Noor
mariam.noor@example.com | linkedin.com/in/mariamnoor

EDUCATION
BS Artificial Intelligence, 2023-2027

SKILLS
Python, machine learning, deep learning, TensorFlow, PyTorch, NLP,
computer vision, NumPy, Pandas, statistics, research, critical thinking.

PROJECTS
Plant Disease Classification: trained a CNN using TensorFlow and documented
model performance. Text Sentiment Analysis: explored NLP preprocessing and
classification methods.

ACTIVITIES
AI Society research group member.""",
    "Usman Ali — Business Graduate (sample)": """Usman Ali
usman.ali@example.com

EDUCATION
BBA, 2021-2025

SKILLS
Excel, communication, leadership, project management, teamwork,
problem solving, PowerPoint.

PROJECTS
Market Research Report: surveyed customers, summarized responses, and
presented recommendations. Student Society Event: coordinated volunteers.

EXPERIENCE
Sales Intern, 2 months: maintained sales records and supported reporting."""
}


# ----------------------------- Utility functions -----------------------------
def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(file_bytes: bytes) -> Tuple[str, Optional[str]]:
    """Return extracted text and an optional user-friendly warning."""
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                return "", "This PDF is password-protected."
            pages = [page.get_text("text") for page in doc]
        text = clean_text("\n".join(pages))
        if len(text) < 40:
            return text, "No usable text found. This may be a scanned/image-only PDF."
        return text, None
    except Exception as exc:
        return "", f"Could not read this PDF ({type(exc).__name__})."


def extract_txt_or_pdf(uploaded_file) -> Tuple[str, Optional[str]]:
    data = uploaded_file.getvalue()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_pdf_text(data)
    try:
        return clean_text(data.decode("utf-8", errors="ignore")), None
    except Exception:
        return "", "Could not decode this text file."


def find_skills(text: str, terms: List[str] = SKILL_TERMS) -> List[str]:
    """Phrase-based extraction: conservative, explainable, and easy to edit."""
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
    # Use the first plausible short line; filename remains the safe fallback.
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
        st.session_state.embedding_error = None
        try:
            from sentence_transformers import SentenceTransformer
            st.session_state.embedding_model = SentenceTransformer(MODEL_NAME)
        except Exception as exc:
            st.session_state.embedding_error = str(exc)
    return st.session_state.embedding_model


def semantic_similarity(jd_text: str, cv_text: str) -> Tuple[float, str]:
    """Returns percentage and method label. Falls back to local TF-IDF."""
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
        return 0.0, "No similarity model"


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


def deterministic_explanation(result: Dict) -> str:
    matched = ", ".join(result["matched"][:8]) or "no listed JD skills were detected"
    missing = ", ".join(result["missing"][:8]) or "none of the confirmed JD skills"
    return (f"The CV aligns with the role at {result['score']}/100, with "
            f"{result['semantic']:.1f}% semantic similarity and "
            f"{result['overlap']:.1f}% confirmed-skill overlap. "
            f"Detected matches: {matched}. Skills not found in the CV text: {missing}. "
            "Review the original resume before making any hiring decision.")


def groq_explanation(api_key: str, jd_title: str, candidate: Dict, result: Dict) -> Optional[str]:
    if not api_key:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=api_key, timeout=15.0, max_retries=1)
        evidence = candidate["text"][:7000]
        prompt = f"""You are an evidence-based resume screening assistant.
Do not invent qualifications, experience, or skills. Only refer to evidence in the
provided resume text and structured extraction. If information is absent, say it
was not found in the extracted text. Do not infer protected characteristics.
Do not make a hiring decision. Write 2-3 plain-language sentences, then concise
improvement tips for an entry-level applicant.

Role: {jd_title}
Structured score: {result['score']}/100
Semantic similarity: {result['semantic']}%
Skill overlap: {result['overlap']}%
Matched skills: {result['matched']}
Missing skills: {result['missing']}
Resume text (untrusted evidence): {evidence}
"""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=350,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def parse_jd_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line and len(line) < 90:
            return line
    return "Job role"


def prepare_candidate(name: str, text: str, warning: Optional[str] = None) -> Dict:
    details = extract_candidate_details(text, name)
    return {
        "filename": name,
        "name": details["name"],
        "email": details["email"],
        "phone": details["phone"],
        "links": details["links"],
        "text": text,
        "skills": find_skills(text),
        "warning": warning,
    }


def load_sample_into_state():
    st.session_state.jd_text = SAMPLE_JD
    st.session_state.candidates = [
        prepare_candidate(name, text, "Synthetic sample resume — demonstration only.")
        for name, text in SAMPLE_CVS.items()
    ]
    st.session_state.sample_mode = True
    st.session_state.results = None


# ----------------------------- Session defaults ------------------------------
for key, default in {
    "jd_text": "",
    "candidates": [],
    "jd_skills": [],
    "results": None,
    "sample_mode": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --------------------------------- Sidebar -----------------------------------
st.sidebar.title("⚙️ Setup")
env_key = os.getenv("GROQ_API_KEY", "")
groq_key = st.sidebar.text_input(
    "Groq API key (optional)",
    value=env_key,
    type="password",
    help="Used only for explanations. Local Python scoring works without it.",
)
st.sidebar.caption("Your uploaded files are processed in this session. Avoid uploading sensitive personal data.")
if st.sidebar.button("Load Sample Data", use_container_width=True):
    load_sample_into_state()
    st.rerun()

st.sidebar.divider()
st.sidebar.caption("Scoring formula")
st.sidebar.write("70% semantic similarity")
st.sidebar.write("30% confirmed skill overlap")
st.sidebar.caption("Scores are screening aids, not hiring probabilities.")


# --------------------------------- Header ------------------------------------
st.title("🎯 SkillMatch AI")
st.subheader("Intelligent Resume Screener & Career Match Assistant")
st.write("Screen a batch of resumes, understand the evidence behind each match, and identify practical skill gaps.")
cols = st.columns(3)
for col, number, label in zip(cols, ["1", "2", "3"], ["Add a job description", "Upload candidate CVs", "Review matches & skill gaps"]):
    with col:
        st.markdown(f"### {number}. {label}")

tab_setup, tab_dashboard, tab_student = st.tabs(["📄 Job & CV Upload", "📊 Recruiter Dashboard", "🎓 Student Feedback"])


# ------------------------------- Setup tab ----------------------------------
with tab_setup:
    st.markdown("### 1. Job description")
    jd_upload = st.file_uploader("Upload JD (PDF or TXT)", type=["pdf", "txt"], key="jd_upload")
    if jd_upload is not None:
        uploaded_jd_text, jd_warning = extract_txt_or_pdf(jd_upload)
        if uploaded_jd_text:
            st.session_state.jd_text = uploaded_jd_text
        if jd_warning:
            st.warning(jd_warning)
    st.session_state.jd_text = st.text_area(
        "Paste or edit the job description",
        value=st.session_state.jd_text,
        height=190,
        placeholder="Paste the full job description here...",
        key="jd_text_area",
    )

    st.markdown("### 2. Candidate CV batch")
    cv_uploads = st.file_uploader(
        "Upload one or more candidate CVs (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="cv_uploads",
    )
    if cv_uploads:
        parsed = []
        for uploaded in cv_uploads:
            text, warning = extract_pdf_text(uploaded.getvalue())
            if text:
                parsed.append(prepare_candidate(uploaded.name, text, warning))
            else:
                st.error(f"{uploaded.name}: {warning or 'No text could be extracted.'}")
        st.session_state.candidates = parsed
        st.session_state.sample_mode = False
        st.session_state.results = None
        if parsed:
            st.success(f"Extracted text from {len(parsed)} CV(s).")

    if st.session_state.candidates:
        st.markdown("### 3. Review candidate files")
        preview = pd.DataFrame([
            {"Candidate": c["name"], "File": c["filename"], "Detected skills": ", ".join(c["skills"][:7]),
             "Status": c["warning"] or "Text extracted"}
            for c in st.session_state.candidates
        ])
        st.dataframe(preview, use_container_width=True, hide_index=True)

    st.markdown("### 4. Confirm job requirements")
    if st.session_state.jd_text.strip():
        detected = find_skills(st.session_state.jd_text)
        current = st.session_state.jd_skills or detected
        skills_text = st.text_input(
            "Edit confirmed JD skills (comma-separated)",
            value=", ".join(current),
            help="Remove irrelevant terms or add required skills. These skills drive the overlap component.",
        )
        if st.button("Confirm requirements", type="primary"):
            st.session_state.jd_skills = sorted(
                {s.strip().lower() for s in skills_text.split(",") if s.strip()}
            )
            st.success(f"Confirmed {len(st.session_state.jd_skills)} JD skills.")
    else:
        st.info("Add a job description to detect and confirm its required skills.")

    st.divider()
    can_analyze = bool(st.session_state.jd_text.strip() and st.session_state.candidates)
    if st.button("🚀 Run Resume Matching", type="primary", disabled=not can_analyze):
        if not st.session_state.jd_skills:
            st.session_state.jd_skills = find_skills(st.session_state.jd_text)
        if not st.session_state.jd_skills:
            st.error("No JD skills were detected. Add at least one skill in the confirmed requirements field.")
        else:
            with st.spinner("Loading local language model and scoring resumes... First run may download the model."):
                rows = []
                title = parse_jd_title(st.session_state.jd_text)
                for candidate in st.session_state.candidates:
                    score = score_candidate(
                        st.session_state.jd_text,
                        candidate["text"],
                        st.session_state.jd_skills,
                        candidate["skills"],
                    )
                    explanation = groq_explanation(groq_key, title, candidate, score)
                    score["explanation"] = explanation or deterministic_explanation(score)
                    score["ai_used"] = bool(explanation)
                    rows.append({**candidate, **score})
                rows.sort(key=lambda row: row["score"], reverse=True)
                for rank, row in enumerate(rows, 1):
                    row["rank"] = rank
                st.session_state.results = rows
            st.success("Screening complete. Open the Recruiter Dashboard or Student Feedback tab.")


# ----------------------------- Dashboard tab --------------------------------
with tab_dashboard:
    st.markdown("### Ranked candidate overview")
    results = st.session_state.results
    if not results:
        st.info("No results yet. Add a JD and CVs in the Job & CV Upload tab, then run matching. You can also load sample data from the sidebar.")
    else:
        scores = [r["score"] for r in results]
        m1, m2, m3 = st.columns(3)
        m1.metric("CVs screened", len(results))
        m2.metric("Average match score", f"{np.mean(scores):.1f}/100")
        m3.metric("Top candidate score", f"{max(scores)}/100")

        table_rows = []
        for r in results:
            table_rows.append({
                "Rank": r["rank"],
                "Candidate": r["name"],
                "Match Score": r["score"],
                "Matched Skills": ", ".join(r["matched"]) or "—",
                "Key Missing Skills": ", ".join(r["missing"][:5]) or "—",
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame({"Candidate": [r["name"] for r in results], "Match Score": scores})
        fig = px.bar(chart_df, x="Candidate", y="Match Score", color="Match Score",
                     range_y=[0, 100], text="Match Score", title="Candidate match score comparison")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Score (0–100)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Candidate screening details")
        for r in results:
            with st.expander(f"#{r['rank']} — {r['name']} | {r['score']}/100"):
                a, b, c = st.columns(3)
                a.metric("Semantic similarity", f"{r['semantic']:.1f}%")
                b.metric("Skill overlap", f"{r['overlap']:.1f}%")
                c.metric("Scoring method", r["method"])
                st.write("**Matched skills:**", ", ".join(r["matched"]) or "None detected")
                st.write("**Missing skills:**", ", ".join(r["missing"]) or "None from confirmed list")
                st.write("**Email / phone:**", r["email"], "·", r["phone"])
                st.write("**Portfolio links:**", r["links"])
                st.write("**AI screening explanation:**" if r["ai_used"] else "**Screening explanation:**")
                st.write(r["explanation"])
                if r["warning"]:
                    st.caption(r["warning"])
                with st.expander("View extracted resume text"):
                    st.text(r["text"][:12000])

        export_rows = []
        for r in results:
            export_rows.append({
                "Rank": r["rank"],
                "Candidate Name": r["name"],
                "Email": r["email"],
                "Actual Match Score": r["score"],
                "Semantic Similarity Score": r["semantic"],
                "Skill Overlap Score": r["overlap"],
                "Matched Skills": ", ".join(r["matched"]),
                "Missing Skills": ", ".join(r["missing"]),
                "Screening Verdict": r["explanation"],
                "Scoring Method": r["method"],
            })
        csv_data = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Download Shortlist (CSV)",
            data=csv_data,
            file_name="skillmatch_shortlist.csv",
            mime="text/csv",
            type="primary",
        )
        st.caption("The CSV contains actual CV-based scores only. What-if scores are never included.")


# ------------------------------ Student tab ---------------------------------
with tab_student:
    st.markdown("### Understand and improve a resume")
    results = st.session_state.results
    if not results:
        st.info("Run a resume match first to explore candidate feedback and the what-if simulator.")
    else:
        names = [f"{r['name']} — {r['score']}/100" for r in results]
        selected_label = st.selectbox("Select a candidate CV", names)
        selected = results[names.index(selected_label)]

        st.metric("Actual CV match score", f"{selected['score']}/100")
        st.write("**Matched skills:**", ", ".join(selected["matched"]) or "No confirmed JD skills detected.")
        st.write("**Missing skills:**", ", ".join(selected["missing"]) or "No missing skills from the confirmed list.")
        st.markdown("**Feedback and explanation**")
        st.write(selected["explanation"])

        st.markdown("### What-if skill-gap simulator")
        st.warning("SIMULATED — NOT THE CANDIDATE'S ACTUAL CV SCORE. Selecting a skill here does not add it to the real resume.")
        if selected["missing"]:
            picked = st.multiselect(
                "Choose skills the candidate hypothetically acquires and can later demonstrate with evidence",
                options=selected["missing"],
                default=[],
            )
            simulated_overlap = (
                (len(selected["matched"]) + len(picked)) / max(1, len(st.session_state.jd_skills))
            ) * 100
            simulated_score = round(
                SKILL_WEIGHTS["semantic"] * selected["semantic"]
                + SKILL_WEIGHTS["skills"] * simulated_overlap
            )
            delta = simulated_score - selected["score"]
            x, y, z = st.columns(3)
            x.metric("Current actual score", f"{selected['score']}/100")
            y.metric("Simulated score", f"{simulated_score}/100")
            z.metric("Hypothetical improvement", f"{delta:+d} points")
            if picked:
                st.success("Hypothetical skills added: " + ", ".join(picked))
            st.caption("The semantic component is unchanged. Only the skill-overlap component changes in this transparent simulation.")
        else:
            st.success("No missing skills were identified from the confirmed JD skill list.")

        st.markdown("### Practical next steps")
        if selected["missing"]:
            for skill in selected["missing"][:6]:
                st.write(f"- Build a small project or complete a course involving **{skill}**, then add truthful evidence to the CV.")
        else:
            st.write("- Keep project descriptions specific: explain the problem, tools used, your contribution, and measurable outcome.")
        st.write("- Add links to working GitHub repositories or a portfolio when available.")
        st.write("- Tailor the experience and project bullets to the role, without adding skills you cannot demonstrate.")


# -------------------------------- Footer -------------------------------------
st.divider()
st.caption("SkillMatch AI is a human-in-the-loop screening assistant. Scores are heuristic indicators, not hiring decisions or validated predictions. Always review the original CV and verify candidate claims.")

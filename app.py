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
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #0D9488;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    height: 100%;
}
.workflow-card h4 {
    margin: 0 0 0.3rem 0;
    color: #0F172A;
    font-size: 1.02rem;
    font-weight: 700;
}
.workflow-card p {
    margin: 0;
    color: #475569;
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
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 14px 18px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    color: #0F172A;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #475569 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #0F172A !important;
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

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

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

# ----------------------------- Dashboard Tab --------------------------------


def deterministic_explanation(result):
    m = ", ".join(result["matched"][:8]) or "none"
    ms = ", ".join(result["missing"][:8]) or "none"
    return f"Score: {result['score']}/100 ({result['semantic']:.1f}% semantic, {result['overlap']:.1f}% skill overlap). Matched: {m}. Missing: {ms}."

def prepare_candidate(name, text, warning=None):
    d = extract_candidate_details(text, name)
    return {"filename": name, "name": d["name"], "email": d["email"], "phone": d["phone"], "links": d["links"], "text": text, "skills": find_skills(text), "warning": warning}

for k, v in {"jd_text": "", "candidates": [], "jd_skills": [], "results": None}.items():
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.title("🎯 SkillMatch AI")
    if st.button("🚀 Load Sample Data (Demo)", type="primary", use_container_width=True):
        st.session_state.jd_text = SAMPLE_JD
        st.session_state.jd_skills = find_skills(SAMPLE_JD)
        st.session_state.candidates = [prepare_candidate(k, v) for k, v in SAMPLE_CVS.items()]
        st.session_state.results = None
        st.rerun()
    groq_key = st.text_input("Groq API Key (optional)", type="password")

st.markdown('<div class="hero-banner"><h1>🎯 SkillMatch AI</h1><p>Intelligent Resume Screener & Career Match Assistant</p></div>', unsafe_allow_html=True)
tab_setup, tab_dashboard, tab_student = st.tabs(["📄 1. Setup & Upload", "📊 2. Recruiter Dashboard", "🎓 3. Student Simulator"])

with tab_setup:
    st.text_area("Job Description", key="jd_text", height=150)

    uploaded_files = st.file_uploader(
        "Upload Candidate CVs (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"cv_uploader_{st.session_state.uploader_key}",
        help="Upload one or more resumes to compare against the job description.",
    )

    if uploaded_files:
        uploaded_candidates = []
        for file in uploaded_files:
            text, warning = extract_txt_or_pdf(file)
            if warning:
                st.warning(f"⚠️ **{file.name}**: {warning}")
            if text.strip():
                uploaded_candidates.append(prepare_candidate(file.name, text, warning))
        st.session_state.candidates = uploaded_candidates
        st.success(f"📄 {len(uploaded_candidates)} CV(s) loaded and ready to screen.")

    if st.session_state.candidates:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info(f"✅ **{len(st.session_state.candidates)} CV(s) currently loaded:**")
        with col2:
            if st.button("🗑️ Clear CVs", use_container_width=True):
                st.session_state.candidates = []
                st.session_state.results = []
                st.session_state.uploader_key += 1
                st.rerun()

        for c in st.session_state.candidates:
            st.write(f"- **{c['name']}** ({len(c['skills'])} skills detected)")

    if st.button("🚀 Run Resume Matching", type="primary", use_container_width=True):
        if not st.session_state.jd_text.strip() and not st.session_state.candidates:
            st.session_state.jd_text = SAMPLE_JD
            st.session_state.candidates = [prepare_candidate(k, v) for k, v in SAMPLE_CVS.items()]
        elif not st.session_state.jd_text.strip():
            st.error("Please enter a Job Description before running matching.")
            st.stop()
        elif not st.session_state.candidates:
            st.error("Please upload at least one CV or click **Load Sample Data** in the sidebar.")
            st.stop()

        st.session_state.jd_skills = find_skills(st.session_state.jd_text)

        rows = []
        for idx, c in enumerate(st.session_state.candidates, 1):
            sc = score_candidate(
                st.session_state.jd_text,
                c["text"],
                st.session_state.jd_skills,
                c["skills"],
            )
            sc["explanation"] = deterministic_explanation(sc)
            sc["ai_used"] = False
            rows.append({**c, **sc})

        rows.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(rows, 1):
            r["rank"] = i

        st.session_state.results = rows
        st.success("✅ Done! Open recruiter  or student dashboard.")


with tab_dashboard:
    results = st.session_state.results
    if not results:
        st.info("👈 Click **Load Sample Data** in the sidebar, then click **Run Resume Matching** in Tab 1.")
    else:
        scores = [r["score"] for r in results]
        m1, m2, m3 = st.columns(3)
        m1.metric("CVs Screened", len(results))
        m2.metric("Average Match Score", f"{np.mean(scores):.1f} / 100")
        m3.metric("Top Candidate Score", f"{max(scores)} / 100")

        st.write("")
        chart_col, table_col = st.columns([1.1, 1.3], gap="large")

        with chart_col:
            with st.container(border=True):
                st.subheader("📊 Score Comparison")
                chart_df = pd.DataFrame({"Candidate": [r["name"] for r in results], "Match Score": scores})
                fig = px.bar(
                    chart_df,
                    x="Candidate",
                    y="Match Score",
                    color="Match Score",
                    color_continuous_scale=["#F59E0B", "#0D9488", "#0F766E"],
                    range_y=[0, 110],
                    text="Match Score",
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(
                    showlegend=False,
                    coloraxis_showscale=False,
                    xaxis_title="",
                    yaxis_title="Score (0–100)",
                    margin=dict(t=15, b=15, l=10, r=10),
                    height=330,
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)

        with table_col:
            with st.container(border=True):
                st.subheader("🏆 Ranked Leaderboard")
                table_rows = [
                    {
                        "Rank": r["rank"],
                        "Candidate": r["name"],
                        "Match Score": r["score"],
                        "Matched Skills": ", ".join(r["matched"]) or "—",
                        "Key Missing Skills": ", ".join(r["missing"][:5]) or "—",
                    }
                    for r in results
                ]
                st.dataframe(
                    pd.DataFrame(table_rows),
                    use_container_width=True,
                    hide_index=True,
                    height=330,
                    column_config={
                        "Match Score": st.column_config.ProgressColumn(
                            "Match Score",
                            format="%d / 100",
                            min_value=0,
                            max_value=100,
                        )
                    },
                )

        st.subheader("🧠 Candidate Screening Details")
        for r in results:
            badge = "🟢 Strong Fit" if r["score"] >= 75 else ("🟡 Moderate Fit" if r["score"] >= 50 else "🔴 Low Fit")
            with st.expander(f"#{r['rank']} — {r['name']}  |  {r['score']}/100  ({badge})", expanded=(r["rank"] == 1)):
                left_d, right_d = st.columns([2.2, 1], gap="medium")
                with left_d:
                    st.markdown("**AI Screening Explanation:**" if r["ai_used"] else "**Screening Explanation:**")
                    st.write(r["explanation"])
                    st.markdown("**✅ Matched Skills:**", unsafe_allow_html=True)
                    st.markdown(render_skill_pills(r["matched"], "match"), unsafe_allow_html=True)
                    st.markdown("**❌ Missing Skills:**", unsafe_allow_html=True)
                    st.markdown(render_skill_pills(r["missing"], "miss"), unsafe_allow_html=True)
                    st.write("")
                    st.caption(f"📧 {r['email']}  ·  📞 {r['phone']}  ·  🔗 {r['links']}")

                with right_d:
                    st.metric("Semantic Similarity", f"{r['semantic']:.1f}%")
                    st.metric("Skill Overlap", f"{r['overlap']:.1f}%")
                    st.caption(f"Engine: `{r['method']}`")

        export_rows = [
            {
                "Rank": r["rank"],
                "Candidate Name": r["name"],
                "Email": r["email"],
                "Actual Match Score": r["score"],
                "Semantic Similarity Score": r["semantic"],
                "Skill Overlap Score": r["overlap"],
                "Matched Skills": ", ".join(r["matched"]),
                "Missing Skills": ", ".join(r["missing"]),
                "Screening Verdict": r["explanation"],
            }
            for r in results
        ]
        csv_data = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Download Shortlist (CSV)",
            data=csv_data,
            file_name="skillmatch_shortlist.csv",
            mime="text/csv",
            type="primary",
        )

# ------------------------------ Student Tab ---------------------------------
with tab_student:
    results = st.session_state.results
    if not results:
        st.info("👈 Run a resume match first in **1. Job & CV Upload** to explore candidate feedback and the simulator.")
    else:
        names = [f"{r['name']} — {r['score']}/100" for r in results]
        selected_label = st.selectbox("👤 Select a candidate CV to inspect", names)
        selected = results[names.index(selected_label)]

        s_left, s_right = st.columns(2, gap="large")

        with s_left:
            with st.container(border=True):
                st.subheader("📋 Current CV Evaluation")
                st.metric("Actual CV Match Score", f"{selected['score']} / 100")
                st.markdown("**✅ Matched Skills:**", unsafe_allow_html=True)
                st.markdown(render_skill_pills(selected["matched"], "match"), unsafe_allow_html=True)
                st.write("")
                st.markdown("**❌ Missing Skills:**", unsafe_allow_html=True)
                st.markdown(render_skill_pills(selected["missing"], "miss"), unsafe_allow_html=True)
                st.divider()
                st.markdown("**💡 Feedback & Explanation**")
                st.info(selected["explanation"])

        with s_right:
            with st.container(border=True):
                st.subheader("🧪 What-If Skill-Gap Simulator")
                st.warning("SIMULATED — NOT THE CANDIDATE'S ACTUAL CV SCORE.")

                if selected["missing"]:
                    picked = st.multiselect(
                        "Choose skills to hypothetically add:",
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
                    x.metric("Actual Score", f"{selected['score']}/100")
                    y.metric("Simulated Score", f"{simulated_score}/100")
                    z.metric("Improvement", f"{delta:+d} pts")
                    st.progress(min(100, simulated_score) / 100)
                else:
                    st.success("🎉 No missing skills identified!")

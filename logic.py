import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
    "prompt engineering", "generative ai", "llm", "agile",
]

def extract_skills(text):
    if not text:
        return []
    lowered = text.lower()
    found = []
    for skill in SKILL_TERMS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, lowered):
            found.append(skill)
    return sorted(set(found))

def get_match_score(cv_text, job_text):
    if not cv_text or not job_text or not cv_text.strip() or not job_text.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        vectors = vectorizer.fit_transform([job_text, cv_text])
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        score = max(0.0, min(1.0, float(similarity))) * 100
        return round(score, 1)
    except Exception:
        return 0.0

def _simple_explanation(cv_skills, job_skills, score):
    missing = [s for s in job_skills if s not in cv_skills]
    if missing:
        return (
            f"The match score is {score}/100. "
            f"Skills not found in the CV: {', '.join(missing[:5])}. "
            f"Next, learn {missing[0]} and add a small project using it."
        )
    return f"The match score is {score}/100. All listed job skills were found in the CV."

def get_groq_explanation(cv_skills, job_skills, score):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return _simple_explanation(cv_skills, job_skills, score)
    missing = [s for s in job_skills if s not in cv_skills]
    prompt = f"""You are a helpful career assistant. Write 2 to 3 short lines in simple English explaining why the CV got this score, which skill is missing, and what to learn next. Do not make up skills.
Match score: {score}/100
Skills found: {", ".join(cv_skills) or "none"}
Skills needed: {", ".join(job_skills) or "none"}
Missing skills: {", ".join(missing) or "none"}"""
    try:
        from groq import Groq
        client = Groq(api_key=api_key, timeout=15.0, max_retries=1)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return _simple_explanation(cv_skills, job_skills, score)

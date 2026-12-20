# 🎯 SkillMatch AI
### Intelligent Resume Screener & Career Match Assistant

SkillMatch AI is an AI-powered resume screening and career matching application that helps recruiters evaluate multiple resumes against a job description. It uses Natural Language Processing (NLP), semantic similarity, and skill matching to calculate explainable candidate match scores and rank applicants.

The platform also helps students and job seekers identify missing skills and understand how their resumes align with their target job roles.

## 🚀 Key Features

- **Job Description Analysis:** Extracts relevant skills and requirements from a job description.
- **Batch Resume Screening:** Processes multiple PDF resumes.
- **Skill Extraction:** Identifies technical and soft skills from candidate resumes.
- **Semantic Matching:** Understands contextual similarities between job descriptions and resumes.
- **Hybrid Match Scoring:** Combines semantic similarity and skill overlap.
- **Candidate Ranking:** Automatically ranks candidates based on their match scores.
- **Recruiter Dashboard:** Displays candidate rankings, score comparisons, and screening details.
- **Skill-Gap Analysis:** Highlights matched and missing skills.
- **What-If Skill Simulator:** Allows students to explore hypothetical skill improvements without changing their actual resume score.
- **CSV Export:** Enables recruiters to download candidate screening results.
- **Sample Demo:** Provides sample job descriptions and fictional candidate profiles for demonstration.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Semantic embeddings |
| Scikit-learn | TF-IDF and cosine similarity |
| NumPy | Numerical calculations |
| Pandas | Data processing and CSV export |
| Plotly | Interactive data visualization |
| Groq API | Optional AI-generated explanations |

## ⚙️ How It Works

1. User enters a job description and uploads multiple resumes.
2. The system extracts and cleans text from the documents.
3. Relevant skills are identified from the job description and resumes.
4. Sentence Transformers calculates semantic similarity between the job description and each resume.
5. The system calculates skill overlap.
6. Both scores are combined to generate an overall match score.
7. Candidates are ranked in descending order.
8. Results are displayed on the recruiter dashboard.
9. Users can inspect skill gaps, try the skill simulator, and export results.

## 📊 Matching Algorithm

SkillMatch AI uses a hybrid scoring approach:

**Overall Match Score:**

`Match Score = (0.70 × Semantic Similarity) + (0.30 × Skill Overlap)`

Where:

- **Semantic Similarity (70%):** Measures how closely the resume content relates to the job description using NLP.
- **Skill Overlap (30%):** Measures the percentage of confirmed job-description skills found in the candidate's resume.

The system uses Sentence Transformers (`all-MiniLM-L6-v2`) for semantic matching and TF-IDF as a fallback when the embedding model is unavailable.

*Note: Match scores are prioritization aids, not probabilities of job success.*

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd SkillMatch-AI
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install streamlit pymupdf numpy pandas scikit-learn plotly sentence-transformers
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
SkillMatch-AI/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
│
└── sample_data/        # Optional sample demonstration files
```

## 🎯 Target Users

**Recruiters and HR Teams**
- Reduce manual resume screening effort.
- Compare multiple candidates efficiently.
- Identify relevant skills and candidate strengths.
- Generate ranked candidate shortlists.

**Students and Job Seekers**
- Evaluate resumes against target job descriptions.
- Identify missing job-related skills.
- Understand areas for improvement.
- Explore hypothetical skill development opportunities.

## 🔒 Responsible AI

SkillMatch AI is designed as a decision-support system, not an automated hiring decision-maker.

- Match scores do not represent hiring probabilities.
- Candidate rankings require human review.
- Hypothetical skills are never presented as verified candidate skills.
- Personal identifiers are excluded from the scoring formula.
- The system does not make final hiring or rejection decisions.

## 🔮 Future Enhancements

- OCR support for scanned resumes.
- DOCX resume support.
- Multilingual resume and job description analysis.
- Improved skill synonym detection.
- Evidence snippets for extracted skills.
- Advanced recruiter analytics.
- ATS integrations.

## 👩‍💻 Project Information

**Project Name:** SkillMatch AI  
**Project Type:** AI-Powered Resume Screening System  
**Platform:** Streamlit Web Application  
**Development Language:** Python

---

**SkillMatch AI — Making Resume Screening Smarter, Faster, and More Explainable.** 🎯

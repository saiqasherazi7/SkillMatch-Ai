# SkillMatch AI — Product Requirements Document

**Version:** 1.0  
**Project type:** 24-hour hackathon MVP  
**Primary platform:** Streamlit web application  
**Primary users:** Recruiters, students, and job seekers

## 1. Product summary

SkillMatch AI screens a batch of PDF resumes against a job description (JD). It extracts text and candidate evidence, identifies skills, calculates an explainable hybrid match score, ranks candidates, and uses Groq (when configured) to explain the results and suggest improvements.

The product is a decision-support tool. It must not make hiring decisions, infer protected characteristics, or present simulated skills as skills a candidate currently has.

## 2. Problem statement

Manual resume screening is time-consuming. Keyword-only screening can miss relevant candidates who describe equivalent experience using different wording. Students also receive little actionable feedback about the skills missing from a target role.

## 3. Goals and success criteria

- Accept pasted or uploaded JD text and multiple PDF resumes.
- Extract text from text-based PDFs and gracefully report unreadable/image-only files.
- Extract editable JD skills and evidence-backed candidate skills.
- Produce reproducible 0–100 scores using semantic similarity and skill overlap.
- Rank candidates and show matched/missing skills transparently.
- Provide optional Groq explanations without making scoring depend on the API.
- Offer a clearly labelled what-if simulator and downloadable CSV.
- Make a sample demo possible with one click.

**MVP demo target:** A user loads sample data, runs screening, views a ranked shortlist, opens a candidate explanation, and tries the skill simulator in under 30 seconds after the model is loaded.

## 4. Non-goals

- Automated hiring/rejection or final candidate selection.
- Identity verification, background checks, or credential validation.
- OCR for scanned/image-only PDFs in the first release.
- Database, accounts, multi-tenant storage, or persistent resume retention.
- Full ATS integrations or a vector database / RAG pipeline.

## 5. Target users and user stories

### Recruiter
- As a recruiter, I can paste/upload a JD and upload multiple CV PDFs.
- I can review and edit extracted JD skills before scoring.
- I can compare ranked candidates, matched skills, and missing skills.
- I can export a shortlist as CSV.

### Student / job seeker
- As a job seeker, I can inspect my resume against a target JD.
- I can understand which requirements are evidenced in my CV and which are not.
- I can receive practical suggestions to improve my resume.
- I can test hypothetical skill additions without confusing them with my actual score.

## 6. Core workflow

1. Enter or upload the JD.
2. Upload multiple PDF CVs, or load sample data.
3. Extract text and propose JD skills.
4. Confirm/edit the JD skills.
5. Run scoring and rank candidates.
6. Inspect candidate details and optional AI explanation.
7. Use the what-if simulator.
8. Download the CSV shortlist.

## 7. Functional requirements

### FR-1: JD input
- Support pasted text and PDF/TXT upload.
- Extract the JD title, role text, and skills where possible.
- Allow users to edit the extracted skill list.
- Do not silently treat inferred skills as mandatory; user confirmation is required.

### FR-2: Batch resume upload
- Accept multiple PDF files.
- Extract text using PyMuPDF.
- Catch per-file errors so one bad PDF does not stop the batch.
- Report password-protected, corrupt, empty, and likely image-only PDFs.

### FR-3: Candidate parsing
- Extract candidate name where reasonably identifiable.
- Extract email, phone, and portfolio URLs using conservative patterns.
- Identify technical/soft skills from a transparent editable skill dictionary.
- Show the extracted text/evidence for human review.

### FR-4: Matching and scoring
- Generate embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Calculate cosine similarity between JD and CV text.
- Calculate skill overlap as matched JD skills / confirmed JD skills.
- Default formula: **70% semantic similarity + 30% skill overlap**.
- Normalize cosine similarity to a 0–100 display score using `max(0, cosine) * 100`.
- Show component scores and the formula. Scores are prioritization aids, not probabilities of job success.
- If the embedding model cannot load, fall back to TF-IDF cosine similarity and label the fallback.

### FR-5: Ranking and dashboard
- Sort candidates by actual score, descending.
- Show screened count, average score, and top score.
- Show rank, candidate, score, matched skills, and missing skills.
- Provide a score comparison chart and expandable candidate details.

### FR-6: AI explanations
- Use Groq only for explanations and coaching, never for numeric scoring.
- Pass structured scores and extracted evidence to the LLM.
- Instruct the model not to invent credentials or claim unverified skills.
- If no API key is available, or a timeout/rate limit occurs, retain all Python scores and provide a deterministic explanation.
- API key can be entered in the sidebar or read from `GROQ_API_KEY`.

### FR-7: What-if simulator
- Let the user select a candidate and tick missing JD skills.
- Recalculate the hypothetical skill-overlap component and total score.
- Clearly label results as **SIMULATED — NOT THE CANDIDATE'S ACTUAL CV SCORE**.
- Explain that acquiring a skill alone is not proof of proficiency; the candidate should add truthful evidence/projects.

### FR-8: Export
- Download CSV with rank, candidate, actual score, semantic score, skill overlap score, matched/missing skills, and AI/deterministic verdict.
- Do not export simulated scores as actual scores.

### FR-9: Sample demo
- Include one sample JD and five synthetic sample resumes.
- Mark them clearly as fictional demonstration data.

## 8. Non-functional requirements

- Beginner-friendly, modular, readable Python.
- Runs locally with `streamlit run app.py`.
- No database or authentication required.
- Per-file fault tolerance.
- Clear loading messages for first-time model download.
- Session-only handling of uploaded files; do not persist resumes.
- Avoid logging API keys or full resume contents.

## 9. Technical architecture

- **UI:** Streamlit tabs and sidebar.
- **PDF extraction:** PyMuPDF (`fitz`).
- **NLP embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`).
- **Fallback similarity:** scikit-learn TF-IDF + cosine similarity.
- **Skill extraction:** curated phrase dictionary + normalized phrase matching.
- **Data handling:** pandas / NumPy.
- **Charts:** Plotly.
- **Explanations:** Groq API using `llama-3.3-70b-versatile` (optional).

## 10. Scoring details

Let:
- `S` = semantic similarity percentage.
- `K` = matched confirmed JD skills / total confirmed JD skills × 100.

Then:

`Actual Match Score = round(0.70 × S + 0.30 × K)`

This is an MVP heuristic, not a statistically validated hiring predictor. The weights should be configurable only after validation. Do not include name, email, phone, age, gender, photo, or other personal identifiers in the score.

For the simulator, selected missing skills are added only to a temporary hypothetical skill set. The semantic component remains unchanged, while the overlap component is recalculated. This keeps the simulation transparent and avoids pretending that a checkbox changes the resume's semantic evidence.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| PDF layout causes extraction errors | Show extracted text and allow user review; report extraction failures |
| Scanned PDF has no text layer | Explain that OCR is not in MVP and request a text-based PDF |
| Skill dictionary misses synonyms | Allow editing; expand dictionary after testing |
| Embedding download is slow | Show spinner; use TF-IDF fallback if unavailable |
| Groq unavailable | Keep local scoring and deterministic explanations |
| Bias or over-reliance on score | Exclude protected traits; show evidence; require human review |
| False skill inference | Only report skills found in extracted text; expose evidence |

## 12. Acceptance criteria

- User can load sample data and run a batch analysis.
- User can paste/upload a JD and upload multiple PDFs.
- Invalid PDFs do not crash other candidate processing.
- JD skills are editable before analysis.
- Results show semantic, skill-overlap, and overall scores.
- Candidates are correctly sorted by overall score.
- Missing/matched skills are visible.
- Groq failure does not block results.
- Simulator marks all outputs as hypothetical.
- CSV export contains actual scores and no simulated score columns.

## 13. Future enhancements

- OCR for scanned resumes.
- Configurable skill taxonomy and synonym management.
- Evidence snippets for each extracted skill.
- Calibration using labelled historical hiring data.
- Multilingual JD/CV support (including Urdu).
- Fairness evaluation and recruiter feedback loop.
- DOCX resume support and ATS integrations.

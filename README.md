# ResumeIQ – AI Resume Analyzer

**ResumeIQ** is a full-stack AI-powered Resume Analyzer built with **Python, Flask, Google Gemini API (`google-genai`), Pandas, NumPy, PyMuPDF, python-docx, and SQLite**. It accepts PDF and DOCX resumes, extracts structured candidate details, categorizes technical skills, calculates deterministic job-role match percentages, recommends certifications, and stores analysis history locally.

---

## Features

- **Drag-and-Drop Resume Upload**: Supports `.pdf` and `.docx` files up to 5 MB with client- and server-side validation.
- **Document Text Extraction**: Extracts clean text from multi-page PDFs (`PyMuPDF`) and Word paragraphs/tables (`python-docx`).
- **Google Gemini AI Structured Analysis**: Uses the official `google-genai` Python SDK with Pydantic JSON schema enforcement to extract candidate profile, education, skills, projects, experience, strengths, and improvement areas.
- **Pandas & NumPy Skill Analytics**: Normalizes skill aliases, categorizes skills into technical domains with Pandas DataFrames, and computes deterministic weighted role-match percentages using NumPy vectors.
- **6-Card Career Intelligence Dashboard**:
  1. Candidate Overview
  2. Skills Analysis (grouped by category)
  3. Resume Strengths
  4. Areas for Improvement
  5. Recommended Job Roles (matching vs. missing skills + match explanation)
  6. Recommended Certifications (with official course/certification links)
- **SQLite Analysis History**: Automatically initializes SQLite storage so users can revisit or delete previous analyses.
- **Privacy & Prompt-Injection Protection**: Deletes temporary uploaded files immediately after processing and isolates resume text as untrusted input in the Gemini prompt.

---

## Project Structure

```text
Resume Analyzer/
├── app.py                  # Flask application & routes
├── config.py               # Environment & app configuration
├── requirements.txt        # Python dependencies
├── .env                    # Local environment variables (keep secret)
├── .env.example            # Example environment template
├── .gitignore
├── README.md
├── database/
│   ├── __init__.py
│   └── db.py               # SQLite CRUD operations
├── services/
│   ├── __init__.py
│   ├── resume_parser.py    # PDF (PyMuPDF) & DOCX (python-docx) extraction
│   ├── gemini_service.py   # Official Google Gen AI SDK integration
│   └── analysis_service.py # Pandas & NumPy skill categorization and role matching
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── analyze.html
│   ├── results.html
│   └── history.html
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/logo.svg
├── tests/
│   └── test_app.py         # Automated unit & integration tests
└── uploads/                # Temporary upload staging folder (auto-cleaned)
```

---

## How to Obtain & Configure Your Gemini API Key

1. Visit **Google AI Studio**: <https://aistudio.google.com/apikey>
2. Sign in with your Google account and click **Create API Key**.
3. Copy the generated key.
4. Open the `.env` file in the project root (or copy `.env.example` to `.env`):
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-4-hydrogen
   FLASK_SECRET_KEY=replace-with-a-random-secret
   FLASK_DEBUG=True
   PORT=5000
   ```
5. Never commit `.env` or expose your API key in frontend JavaScript.

---

## Local Setup & Running the App

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Make sure `.env` exists in the project root with your `GEMINI_API_KEY`.

### 4. Run the Application

```bash
python app.py
```

Open your browser and visit: **http://127.0.0.1:5000**

---

## Running Automated Tests

```bash
pytest -v
```

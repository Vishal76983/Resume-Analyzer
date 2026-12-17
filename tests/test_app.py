"""Automated unit and end-to-end integration tests for ResumeIQ."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from docx import Document

from app import create_app
from database.db import (
    delete_analysis,
    get_all_analyses,
    get_analysis_by_id,
    init_db,
    save_analysis,
)
from services.analysis_service import (
    categorize_skill,
    normalize_skill,
    process_resume_analysis,
)
from services.gemini_service import (
    GeminiServiceError,
    ResumeAnalysisSchema,
    analyze_resume_with_gemini,
)
from services.resume_parser import ResumeParseError, extract_resume_text


SAMPLE_GEMINI_DICT = {
    "candidate_name": "Aarav Sharma",
    "email": "aarav.sharma@example.com",
    "phone": "+91-9876543210",
    "location": "Bengaluru, India",
    "professional_summary": "Computer Science graduate skilled in Python, Flask, SQL, and Data Analytics.",
    "education": [
        {
            "degree": "B.Tech in Computer Science",
            "institution": "ABC Institute of Technology",
            "year": "2026",
            "gpa_or_score": "8.9 CGPA",
        }
    ],
    "technical_skills": ["Machine Learning", "REST APIs", "Pandas", "NumPy", "Data Analysis"],
    "programming_languages": ["py", "SQL", "JavaScript"],
    "tools_and_technologies": ["Flask", "Git", "PostgreSQL"],
    "soft_skills": ["Problem Solving", "Team Collaboration"],
    "projects": [
        {
            "title": "Smart Expense Tracker",
            "description": "Built a full-stack Flask web app with SQLite persistence and spending analytics.",
            "technologies": ["Python", "Flask", "SQLite", "Pandas"],
        }
    ],
    "work_experience": [
        {
            "role": "Backend Intern",
            "company": "FinTech Labs",
            "duration": "May 2025 – Jul 2025",
            "highlights": ["Developed REST APIs in Flask", "Optimized SQL queries by 25%"],
        }
    ],
    "certifications": [
        {"name": "Python for Everybody", "issuer": "Coursera", "year": "2024"}
    ],
    "strengths": [
        "Strong Python backend and data processing foundation.",
        "Practical internship experience building REST APIs.",
    ],
    "missing_skills": ["Docker", "CI/CD", "Redis"],
    "weak_sections": ["Missing quantifiable metrics on GitHub project impact."],
    "improvement_suggestions": [
        "Add containerization experience with Docker.",
        "Include deployed demo links for major projects.",
    ],
    "recommended_roles": [
        {
            "job_title": "Backend Developer",
            "required_skills": ["Python", "Flask", "SQL", "REST APIs", "PostgreSQL", "Docker", "Git"],
            "role_fit_reason": "Strong alignment with Python, Flask, and SQL internship experience.",
        },
        {
            "job_title": "Data Analyst",
            "required_skills": ["SQL", "Python", "Pandas", "NumPy", "Power BI", "Excel"],
            "role_fit_reason": "Solid foundation in Python data libraries and SQL.",
        },
    ],
    "recommended_certifications": [
        {
            "certification_name": "AWS Certified Cloud Practitioner",
            "provider": "AWS",
            "related_skill": "Cloud & DevOps",
            "reason": "Builds cloud deployment fundamentals to complement Flask backend skills.",
            "official_url": "https://aws.amazon.com/certification/certified-cloud-practitioner/",
        }
    ],
}


def _create_sample_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _create_sample_docx(path: Path, text: str) -> None:
    doc = Document()
    doc.add_heading("Aarav Sharma", level=1)
    doc.add_paragraph(text)
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Programming"
    table.rows[0].cells[1].text = "Python, SQL, JavaScript"
    doc.save(str(path))


def test_pdf_and_docx_extraction(tmp_path: Path):
    pdf_path = tmp_path / "resume.pdf"
    _create_sample_pdf(
        pdf_path,
        "Aarav Sharma\nEmail: aarav@example.com\nSkills: Python, Flask, SQL, Pandas, NumPy\nB.Tech Computer Science",
    )
    pdf_result = extract_resume_text(pdf_path)
    assert pdf_result["file_type"] == "PDF"
    assert "Aarav Sharma" in pdf_result["text"]
    assert "Python" in pdf_result["text"]

    docx_path = tmp_path / "resume.docx"
    _create_sample_docx(
        docx_path,
        "Backend Intern at FinTech Labs. Built Flask REST APIs and SQL dashboards.",
    )
    docx_result = extract_resume_text(docx_path)
    assert docx_result["file_type"] == "DOCX"
    assert "FinTech Labs" in docx_result["text"]
    assert "Python, SQL, JavaScript" in docx_result["text"]


def test_parser_rejects_empty_and_invalid_files(tmp_path: Path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ResumeParseError):
        extract_resume_text(empty_pdf)

    bad_ext = tmp_path / "resume.txt"
    bad_ext.write_text("Hello world resume content long enough for testing", encoding="utf-8")
    with pytest.raises(ResumeParseError):
        extract_resume_text(bad_ext)

    blank_pdf = tmp_path / "blank.pdf"
    _create_sample_pdf(blank_pdf, "   ")
    with pytest.raises(ResumeParseError):
        extract_resume_text(blank_pdf)


def test_pandas_numpy_analysis_processing():
    assert normalize_skill("py") == "Python"
    assert categorize_skill("Flask", "Tools & Technologies") == "Backend & APIs"

    processed = process_resume_analysis(
        SAMPLE_GEMINI_DICT,
        file_meta={"original_filename": "aarav.pdf", "file_type": "PDF", "file_size": 2048, "file_size_kb": 2.0},
    )

    assert processed["candidate"]["name"] == "Aarav Sharma"
    assert "Python" in processed["skills"]["programming_languages"]
    assert processed["skills"]["total_skills"] >= 8
    assert len(processed["skills"]["category_stats"]) >= 3

    roles = processed["recommended_roles"]
    assert len(roles) == 2
    # Backend Developer should match Python, Flask, SQL, REST APIs, PostgreSQL, Git (and miss Docker/Redis/etc.)
    backend_role = next(r for r in roles if r["job_title"] == "Backend Developer")
    assert "Python" in backend_role["matching_skills"]
    assert "Docker" in backend_role["missing_skills"]
    assert 0 < backend_role["match_percentage"] < 100
    assert processed["metrics"]["completeness_score"] > 80


def test_sqlite_history_crud(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    processed = process_resume_analysis(
        SAMPLE_GEMINI_DICT,
        file_meta={"original_filename": "aarav.pdf", "file_type": "PDF", "file_size": 1024, "file_size_kb": 1.0},
    )
    record_id = save_analysis(db_path, processed)
    assert record_id > 0

    all_rows = get_all_analyses(db_path)
    assert len(all_rows) == 1
    assert all_rows[0]["candidate_name"] == "Aarav Sharma"

    loaded = get_analysis_by_id(db_path, record_id)
    assert loaded is not None
    assert loaded["candidate"]["email"] == "aarav.sharma@example.com"

    assert delete_analysis(db_path, record_id) is True
    assert get_analysis_by_id(db_path, record_id) is None


def test_gemini_service_validation_and_mocked_call():
    with pytest.raises(GeminiServiceError):
        analyze_resume_with_gemini("Some resume text", api_key="your_gemini_api_key_here")

    validated_json = ResumeAnalysisSchema.model_validate(SAMPLE_GEMINI_DICT).model_dump_json()
    mock_response = MagicMock()
    mock_response.text = validated_json

    with patch("services.gemini_service.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_client_cls.return_value = mock_client

        result = analyze_resume_with_gemini(
            "Aarav Sharma Python Flask SQL",
            api_key="AIzaFakeTestKeyForUnitTest",
            model_name="gemini-4-hydrogen",
        )
        assert result["candidate_name"] == "Aarav Sharma"
        assert mock_client.models.generate_content.called
        assert mock_client.close.called


def test_flask_end_to_end_workflow(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    db_path = tmp_path / "app_test.db"

    app = create_app(
        {
            "TESTING": True,
            "UPLOAD_FOLDER": upload_dir,
            "DATABASE_PATH": db_path,
            "GEMINI_API_KEY": "AIzaFakeTestKeyForIntegration",
            "GEMINI_MODEL": "gemini-4-hydrogen",
        }
    )
    client = app.test_client()

    # 1. Home and Analyze pages load
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    home_html = home_resp.data.decode("utf-8")
    assert "Analyze Your Resume." in home_html
    assert "Discover Your Career Potential." in home_html
    assert client.get("/analyze").status_code == 200

    # 2. Upload real PDF and mock Gemini API call
    pdf_file = tmp_path / "candidate_cv.pdf"
    _create_sample_pdf(
        pdf_file,
        "Aarav Sharma\naav@example.com\nPython, Flask, SQL, Pandas, NumPy, PostgreSQL, Git\nB.Tech Computer Science",
    )

    with patch("app.analyze_resume_with_gemini", return_value=SAMPLE_GEMINI_DICT):
        with open(pdf_file, "rb") as fh:
            resp = client.post(
                "/analyze",
                data={"resume": (io.BytesIO(fh.read()), "candidate_cv.pdf")},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
            )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    analysis_id = payload["analysis_id"]

    # Temporary uploaded file must be cleaned up
    remaining_uploads = [p for p in upload_dir.iterdir() if p.name != ".gitkeep"]
    assert remaining_uploads == []

    # 3. Results dashboard renders all 6 sections
    results_resp = client.get(f"/results/{analysis_id}")
    assert results_resp.status_code == 200
    html = results_resp.data.decode("utf-8")
    assert "1. Candidate Overview" in html
    assert "2. Skills Analysis" in html
    assert "3. Resume Strengths" in html
    assert "4. Areas for Improvement" in html
    assert "5. Recommended Job Roles" in html
    assert "6. Recommended Certifications" in html
    assert "Aarav Sharma" in html
    assert "Backend Developer" in html

    # 4. History page lists and deletes the record
    history_resp = client.get("/history")
    assert history_resp.status_code == 200
    assert "Aarav Sharma" in history_resp.data.decode("utf-8")

    del_resp = client.post(f"/history/delete/{analysis_id}", follow_redirects=True)
    assert del_resp.status_code == 200
    assert "No Resume Analyses Yet" in del_resp.data.decode("utf-8")

    # 5. DOCX upload + Gemini error still cleans up uploaded temp file
    docx_file = tmp_path / "candidate_cv.docx"
    _create_sample_docx(docx_file, "Aarav Sharma Python Flask SQL PostgreSQL Developer")
    with patch("app.analyze_resume_with_gemini", side_effect=GeminiServiceError("Quota exceeded")):
        with open(docx_file, "rb") as fh:
            err_resp = client.post(
                "/analyze",
                data={"resume": (io.BytesIO(fh.read()), "candidate_cv.docx")},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
            )
    assert err_resp.status_code == 503
    assert err_resp.get_json()["success"] is False
    assert [p for p in upload_dir.iterdir() if p.name != ".gitkeep"] == []

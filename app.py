"""Main Flask application for ResumeIQ – AI Resume Analyzer."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from dotenv import dotenv_values
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from database.db import (
    delete_analysis,
    get_all_analyses,
    get_analysis_by_id,
    init_db,
    save_analysis,
)
from services.analysis_service import process_resume_analysis
from services.gemini_service import GeminiServiceError, analyze_resume_with_gemini
from services.resume_parser import (
    ResumeParseError,
    extract_resume_text,
    is_allowed_file,
)


def _is_api_key_configured(api_key: str) -> bool:
    cleaned = (api_key or "").strip()
    return bool(cleaned) and not cleaned.startswith("your_") and cleaned.lower() not in {
        "your_gemini_api_key_here",
        "your-api-key",
        "changeme",
    }


def _resolve_gemini_settings(app: Flask) -> tuple[str, str]:
    """Read live GEMINI_API_KEY and GEMINI_MODEL from .env unless in test mode."""
    if app.config.get("TESTING"):
        return (
            app.config.get("GEMINI_API_KEY", ""),
            app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
        )

    env_path = Path(app.config["BASE_DIR"]) / ".env"
    env_vals = dotenv_values(env_path) if env_path.exists() else {}
    api_key = (
        env_vals.get("GEMINI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or app.config.get("GEMINI_API_KEY", "")
        or ""
    ).strip()
    model_name = (
        env_vals.get("GEMINI_MODEL")
        or os.getenv("GEMINI_MODEL")
        or app.config.get("GEMINI_MODEL", "gemini-4-hydrogen")
        or "gemini-4-hydrogen"
    ).strip()
    return api_key, model_name


def _wants_json_response() -> bool:
    return (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.accept_mimetypes.best == "application/json"
    )


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory for ResumeIQ."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    db_path = Path(app.config["DATABASE_PATH"])
    upload_folder.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error):
        msg = "File size exceeds the maximum allowed limit of 5 MB."
        if _wants_json_response():
            return jsonify({"success": False, "error": msg}), 413
        flash(msg, "error")
        return redirect(url_for("analyze"))

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/analyze", methods=["GET", "POST"])
    def analyze():
        gemini_api_key, gemini_model = _resolve_gemini_settings(app)
        api_ready = _is_api_key_configured(gemini_api_key)

        if request.method == "GET":
            return render_template("analyze.html", api_ready=api_ready)

        uploaded_file = request.files.get("resume")
        if uploaded_file is None or not uploaded_file.filename:
            msg = "Please select a PDF or DOCX resume file to analyze."
            if _wants_json_response():
                return jsonify({"success": False, "error": msg}), 400
            flash(msg, "error")
            return redirect(url_for("analyze"))

        original_filename = uploaded_file.filename.strip()
        if not is_allowed_file(original_filename):
            msg = "Invalid file format. Only PDF and DOCX files are supported."
            if _wants_json_response():
                return jsonify({"success": False, "error": msg}), 400
            flash(msg, "error")
            return redirect(url_for("analyze"))

        safe_name = secure_filename(original_filename) or "resume.pdf"
        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        temp_path = upload_folder / unique_name

        try:
            uploaded_file.save(str(temp_path))

            # Step 1: Validate & extract text from PDF/DOCX
            parsed = extract_resume_text(
                temp_path,
                max_size_bytes=int(app.config["MAX_CONTENT_LENGTH"]),
            )

            # Step 2: Analyze resume text using Google Gemini API
            gemini_data = analyze_resume_with_gemini(
                resume_text=parsed["text"],
                api_key=gemini_api_key,
                model_name=gemini_model,
            )

            # Step 3: Process skills & match job roles using Pandas + NumPy
            file_meta = {
                "original_filename": original_filename,
                "file_type": parsed["file_type"],
                "file_size": parsed["file_size"],
                "file_size_kb": round(parsed["file_size"] / 1024, 1),
                "char_count": parsed["char_count"],
            }
            dashboard_data = process_resume_analysis(gemini_data, file_meta=file_meta)

            # Step 4: Save to SQLite history
            analysis_id = save_analysis(db_path, dashboard_data)
            redirect_url = url_for("results", analysis_id=analysis_id)

            if _wants_json_response():
                return jsonify(
                    {
                        "success": True,
                        "analysis_id": analysis_id,
                        "redirect_url": redirect_url,
                    }
                )
            return redirect(redirect_url)

        except ResumeParseError as exc:
            msg = str(exc)
            if _wants_json_response():
                return jsonify({"success": False, "error": msg}), 400
            flash(msg, "error")
            return redirect(url_for("analyze"))

        except GeminiServiceError as exc:
            msg = str(exc)
            if _wants_json_response():
                return jsonify({"success": False, "error": msg}), 503
            flash(msg, "error")
            return redirect(url_for("analyze"))

        except Exception:
            msg = "An unexpected error occurred while analyzing the resume. Please try again."
            if _wants_json_response():
                return jsonify({"success": False, "error": msg}), 500
            flash(msg, "error")
            return redirect(url_for("analyze"))

        finally:
            # Protect candidate privacy by deleting the temporary uploaded file
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except OSError:
                pass

    @app.route("/results/<int:analysis_id>")
    def results(analysis_id: int):
        analysis = get_analysis_by_id(db_path, analysis_id)
        if analysis is None:
            flash("The requested analysis report was not found.", "error")
            return redirect(url_for("history"))
        return render_template("results.html", analysis=analysis)

    @app.route("/history")
    def history():
        records = get_all_analyses(db_path)
        return render_template("history.html", records=records)

    @app.route("/history/delete/<int:analysis_id>", methods=["POST"])
    def delete_history(analysis_id: int):
        deleted = delete_analysis(db_path, analysis_id)
        if _wants_json_response():
            return jsonify({"success": deleted})
        if deleted:
            flash("Analysis record deleted from history.", "success")
        else:
            flash("Analysis record not found.", "error")
        return redirect(url_for("history"))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )

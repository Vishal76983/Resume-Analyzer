"""Resume text extraction and validation for PDF and DOCX files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import pymupdf
from docx import Document


class ResumeParseError(Exception):
    """Raised when an uploaded resume cannot be validated or parsed."""


ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_EXTRACTED_CHARS = 40
MAX_EXTRACTED_CHARS = 50000


def is_allowed_file(filename: str) -> bool:
    """Return True if filename has a supported PDF or DOCX extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def get_file_extension(filename: str) -> str:
    """Extract lowercase extension without leading dot."""
    if not filename or "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower()


def validate_uploaded_file(file_path: Path, max_size_bytes: int = MAX_FILE_SIZE_BYTES) -> Tuple[str, int]:
    """Validate existence, extension, non-empty size, and max size of a saved file."""
    if not file_path.exists() or not file_path.is_file():
        raise ResumeParseError("Uploaded file could not be found on the server.")

    ext = file_path.suffix.lstrip(".").lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ResumeParseError("Unsupported file format. Please upload a PDF or DOCX resume.")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ResumeParseError("The uploaded file is empty (0 bytes).")
    if file_size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise ResumeParseError(f"File size exceeds the {max_mb:.0f} MB limit.")

    return ext, file_size


def _clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and strip control characters from extracted resume text."""
    # Remove null bytes and non-printable control chars except newlines/tabs
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw_text)
    # Collapse excessive blank lines and trailing spaces per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    normalized = "\n".join(line for line in lines if line)
    if len(normalized) > MAX_EXTRACTED_CHARS:
        normalized = normalized[:MAX_EXTRACTED_CHARS]
    return normalized


def _extract_pdf_text(file_path: Path) -> str:
    """Extract text from all pages of a PDF using PyMuPDF."""
    try:
        with pymupdf.open(file_path) as doc:
            if doc.is_encrypted:
                raise ResumeParseError(
                    "The PDF is password-protected or encrypted. Please upload an unlocked PDF."
                )
            pages_text = [page.get_text("text") for page in doc]
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError(
            "Unable to read the PDF file. It may be corrupted or not a valid PDF."
        ) from exc

    return "\n".join(pages_text)


def _extract_docx_text(file_path: Path) -> str:
    """Extract text from paragraphs and tables of a DOCX document."""
    try:
        doc = Document(str(file_path))
    except Exception as exc:
        raise ResumeParseError(
            "Unable to read the DOCX file. It may be corrupted or not a valid Word document."
        ) from exc

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Preserve unique cell contents in reading order
                deduped = list(dict.fromkeys(row_cells))
                parts.append(" | ".join(deduped))

    return "\n".join(parts)


def extract_resume_text(file_path: Path, max_size_bytes: int = MAX_FILE_SIZE_BYTES) -> dict:
    """Validate and extract readable text from a PDF or DOCX resume.

    Returns a dictionary containing `text`, `file_type`, `file_size`, and `char_count`.
    """
    ext, file_size = validate_uploaded_file(file_path, max_size_bytes=max_size_bytes)

    raw_text = _extract_pdf_text(file_path) if ext == "pdf" else _extract_docx_text(file_path)
    cleaned_text = _clean_extracted_text(raw_text)

    if len(cleaned_text.strip()) < MIN_EXTRACTED_CHARS:
        raise ResumeParseError(
            "No readable text could be extracted from this resume. "
            "If it is a scanned image PDF, please upload a text-based PDF or DOCX."
        )

    return {
        "text": cleaned_text,
        "file_type": ext.upper(),
        "file_size": file_size,
        "char_count": len(cleaned_text),
    }

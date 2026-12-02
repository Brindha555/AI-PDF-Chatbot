"""Phase 2 Verification Tests: PDF Upload Validation and Text Extraction.

Tests valid multi-page extraction, uploaded file handling, metadata summary,
and error handling for missing, empty, corrupted, blank, and locked PDFs.
"""

import io
from pathlib import Path

import pymupdf
import pytest

from src.pdf_processor import (
    PDFProcessingError,
    extract_pages_from_pdf,
    extract_text_from_pdf,
    get_pdf_metadata,
    save_uploaded_pdf,
)


class MockUploadedFile:
    """Mimics a Streamlit UploadedFile object with .name and .getvalue()."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _create_sample_pdf(path: Path, page_texts: list[str], password: str | None = None) -> Path:
    """Helper to generate a real PDF file for testing using PyMuPDF."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)

    if password:
        doc.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=f"{password}_owner",
        )
    else:
        doc.save(path)
    doc.close()
    return path


def test_extract_multipage_pdf_with_blank_page(tmp_path: Path):
    """Verify multi-page extraction preserves page numbers and skips blank pages."""
    pdf_path = _create_sample_pdf(
        tmp_path / "company_report.pdf",
        [
            "Page 1: Annual revenue grew by 25% in 2025.",
            "",  # Blank page in the middle
            "Page 3: Cloud division led overall growth.",
        ],
    )

    pages = extract_pages_from_pdf(pdf_path)

    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert pages[0]["source"] == "company_report.pdf"
    assert "Annual revenue grew by 25%" in pages[0]["text"]
    assert pages[0]["char_count"] > 0

    assert pages[1]["page_number"] == 3
    assert "Cloud division" in pages[1]["text"]


def test_extract_text_from_pdf_combined(tmp_path: Path):
    """Verify extract_text_from_pdf joins multi-page text cleanly."""
    pdf_path = _create_sample_pdf(
        tmp_path / "notes.pdf",
        ["First section content.", "Second section content."],
    )

    combined = extract_text_from_pdf(pdf_path)
    assert "First section content." in combined
    assert "Second section content." in combined


def test_extract_from_raw_bytes(tmp_path: Path):
    """Verify extraction works directly from in-memory PDF bytes."""
    pdf_path = _create_sample_pdf(tmp_path / "memory.pdf", ["In-memory PDF text."])
    raw_bytes = pdf_path.read_bytes()

    pages = extract_pages_from_pdf(raw_bytes, filename="memory.pdf")
    assert len(pages) == 1
    assert pages[0]["source"] == "memory.pdf"
    assert "In-memory PDF text." in pages[0]["text"]


def test_save_uploaded_pdf_streamlit_style(tmp_path: Path):
    """Verify saving an uploaded PDF object and sanitizing traversal filenames."""
    pdf_path = _create_sample_pdf(tmp_path / "source.pdf", ["Uploaded PDF content."])
    mock_upload = MockUploadedFile(name="../../unsafe_dir/my_doc.pdf", data=pdf_path.read_bytes())

    upload_dir = tmp_path / "uploads"
    saved_path = save_uploaded_pdf(mock_upload, upload_dir=upload_dir)

    assert saved_path.exists()
    assert saved_path.parent == upload_dir
    assert saved_path.name == "my_doc.pdf"
    assert "Uploaded PDF content." in extract_text_from_pdf(saved_path)


def test_save_uploaded_pdf_file_like_read(tmp_path: Path):
    """Verify saving works with standard file-like objects supporting .read()."""
    pdf_path = _create_sample_pdf(tmp_path / "source_io.pdf", ["BytesIO upload test."])
    stream = io.BytesIO(pdf_path.read_bytes())
    stream.name = "stream_doc.pdf"  # type: ignore[attr-defined]

    saved_path = save_uploaded_pdf(stream, upload_dir=tmp_path / "uploads")
    assert saved_path.exists()
    assert saved_path.name == "stream_doc.pdf"


def test_get_pdf_metadata(tmp_path: Path):
    """Verify metadata reports total pages, readable pages, chars, and size."""
    pdf_path = _create_sample_pdf(
        tmp_path / "meta.pdf",
        ["Hello world.", "", "More text here."],
    )

    meta = get_pdf_metadata(pdf_path)
    assert meta["filename"] == "meta.pdf"
    assert meta["total_pages"] == 3
    assert meta["readable_pages"] == 2
    assert meta["total_characters"] > 0
    assert meta["file_size_kb"] > 0


def test_invalid_file_cases(tmp_path: Path):
    """Verify proper errors for missing, empty, non-PDF, and corrupted files."""
    # Missing file
    with pytest.raises(PDFProcessingError, match="not found"):
        extract_pages_from_pdf(tmp_path / "does_not_exist.pdf")

    # Wrong extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Just text", encoding="utf-8")
    with pytest.raises(PDFProcessingError, match="Only '.pdf' files"):
        extract_pages_from_pdf(txt_file)

    # Empty 0-byte PDF
    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_pages_from_pdf(empty_file)

    # Plain text renamed to .pdf (no %PDF header)
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("Not really a PDF", encoding="utf-8")
    with pytest.raises(PDFProcessingError, match="valid PDF"):
        extract_pages_from_pdf(fake_pdf)

    # Corrupted PDF with %PDF header
    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_bytes(b"%PDF-1.4\n%%%corrupted_data_here")
    with pytest.raises(PDFProcessingError, match="corrupted|Invalid|Failed"):
        extract_pages_from_pdf(corrupted_pdf)


def test_blank_pdf_raises_error(tmp_path: Path):
    """Verify a PDF with pages containing no extractable text raises PDFProcessingError."""
    blank_pdf = _create_sample_pdf(tmp_path / "blank.pdf", ["", "   "])

    with pytest.raises(PDFProcessingError, match="No readable text"):
        extract_pages_from_pdf(blank_pdf)


def test_password_protected_pdf_raises_error(tmp_path: Path):
    """Verify an encrypted password-locked PDF raises a clear error."""
    locked_pdf = _create_sample_pdf(
        tmp_path / "locked.pdf",
        ["Secret content"],
        password="mysecretpassword",
    )

    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_pages_from_pdf(locked_pdf)

"""PDF Upload Validation and Text Extraction Module.

Handles validating uploaded PDF files, saving them safely to disk, and
extracting page-by-page text using PyMuPDF (pymupdf).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pymupdf

from config.settings import MAX_PDF_SIZE_MB, UPLOADED_PDFS_DIR


class PDFProcessingError(Exception):
    """Custom exception raised when a PDF cannot be validated or extracted."""


def _validate_size_and_header(size_bytes: int, header_bytes: bytes, doc_name: str) -> None:
    """Validate that a PDF is non-empty, within size limits, and has a PDF header."""
    if size_bytes <= 0:
        raise PDFProcessingError(f"The file '{doc_name}' is empty (0 bytes).")

    max_bytes = MAX_PDF_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise PDFProcessingError(
            f"The file '{doc_name}' is {size_mb:.1f} MB, which exceeds the "
            f"{MAX_PDF_SIZE_MB} MB limit."
        )

    # PDF files contain the '%PDF' signature within the first 1024 bytes.
    if b"%PDF" not in header_bytes[:1024]:
        raise PDFProcessingError(
            f"The file '{doc_name}' does not appear to be a valid PDF document."
        )


def _validate_pdf_extension(filename: str) -> str:
    """Sanitize a filename and verify that it ends with '.pdf'."""
    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise PDFProcessingError("Uploaded file must have a valid filename.")

    if Path(safe_name).suffix.lower() != ".pdf":
        raise PDFProcessingError(
            f"Invalid file type for '{safe_name}'. Only '.pdf' files are supported."
        )
    return safe_name


def _read_uploaded_bytes(uploaded_file: Any) -> Tuple[str, bytes]:
    """Read filename and raw bytes from an uploaded file-like object."""
    raw_name = getattr(uploaded_file, "name", None)
    if not raw_name or not isinstance(raw_name, str):
        raise PDFProcessingError("Uploaded file object must have a valid 'name' attribute.")

    safe_name = _validate_pdf_extension(raw_name)

    if hasattr(uploaded_file, "getvalue"):
        file_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
    else:
        raise PDFProcessingError("Uploaded object does not support reading file bytes.")

    if not isinstance(file_bytes, (bytes, bytearray)):
        raise PDFProcessingError(f"Expected binary data for '{safe_name}', got {type(file_bytes).__name__}.")

    return safe_name, bytes(file_bytes)


def save_uploaded_pdf(
    uploaded_file: Any,
    upload_dir: Union[str, Path] = UPLOADED_PDFS_DIR,
) -> Path:
    """Validate and save an uploaded PDF file (e.g., from Streamlit) to disk.

    Args:
        uploaded_file: A file-like object with `.name` and `.getvalue()` or `.read()`.
        upload_dir: Directory where the PDF will be saved.

    Returns:
        Path to the saved PDF file on disk.

    Raises:
        PDFProcessingError: If the file is missing, not a PDF, empty, or oversized.
    """
    if uploaded_file is None:
        raise PDFProcessingError("No file was uploaded.")

    safe_name, file_bytes = _read_uploaded_bytes(uploaded_file)
    _validate_size_and_header(len(file_bytes), file_bytes[:1024], safe_name)

    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / safe_name
    destination.write_bytes(file_bytes)

    return destination


def _open_pdf_document(
    source: Union[str, Path, bytes, bytearray],
    filename: Optional[str] = None,
) -> Tuple[pymupdf.Document, str, int]:
    """Validate input source and open it safely as a PyMuPDF Document."""
    if isinstance(source, (str, Path)):
        pdf_path = Path(source)
        if not pdf_path.exists():
            raise PDFProcessingError(f"PDF file not found: '{pdf_path}'.")
        if not pdf_path.is_file():
            raise PDFProcessingError(f"Path is not a file: '{pdf_path}'.")

        doc_name = _validate_pdf_extension(filename or pdf_path.name)
        size_bytes = pdf_path.stat().st_size

        with pdf_path.open("rb") as file_handle:
            header = file_handle.read(1024)
        _validate_size_and_header(size_bytes, header, doc_name)

        try:
            doc = pymupdf.open(pdf_path)
        except Exception as exc:
            raise PDFProcessingError(
                f"Failed to open PDF '{doc_name}'. The file may be corrupted."
            ) from exc

        return doc, doc_name, size_bytes

    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        doc_name = _validate_pdf_extension(filename or "uploaded_document.pdf")
        size_bytes = len(raw_bytes)
        _validate_size_and_header(size_bytes, raw_bytes[:1024], doc_name)

        try:
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:
            raise PDFProcessingError(
                f"Failed to parse PDF bytes for '{doc_name}'. The file may be corrupted."
            ) from exc

        return doc, doc_name, size_bytes

    raise PDFProcessingError(
        f"Unsupported PDF source type: '{type(source).__name__}'. Expected file path or bytes."
    )


def extract_pages_from_pdf(
    source: Union[str, Path, bytes, bytearray],
    filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Extract text page by page from a PDF file or raw PDF bytes.

    Args:
        source: File path (`str` or `Path`) or raw PDF `bytes`.
        filename: Optional display name (used in metadata when passing bytes).

    Returns:
        List of dictionaries, one per non-empty page:
        `[{"page_number": 1, "text": "...", "source": "doc.pdf", "char_count": 120}, ...]`

    Raises:
        PDFProcessingError: If the PDF is invalid, encrypted, empty, or contains no text.
    """
    doc, doc_name, _ = _open_pdf_document(source, filename=filename)

    pages_data: List[Dict[str, Any]] = []
    with doc:
        if doc.needs_pass:
            raise PDFProcessingError(
                f"The PDF '{doc_name}' is password-protected. Please unlock it before uploading."
            )

        if len(doc) == 0:
            raise PDFProcessingError(f"The PDF '{doc_name}' contains 0 pages.")

        for page_index, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            if raw_text.strip():
                pages_data.append(
                    {
                        "page_number": page_index,
                        "text": raw_text,
                        "source": doc_name,
                        "char_count": len(raw_text),
                    }
                )

    if not pages_data:
        raise PDFProcessingError(
            f"No readable text was found in '{doc_name}'. "
            "It may be blank or consist solely of scanned images without selectable text."
        )

    return pages_data


def extract_text_from_pdf(
    source: Union[str, Path, bytes, bytearray],
    filename: Optional[str] = None,
) -> str:
    """Extract all readable text from a PDF as a single combined string.

    Args:
        source: File path (`str` or `Path`) or raw PDF `bytes`.
        filename: Optional display name for error messages.

    Returns:
        Combined text across all readable pages separated by blank lines.
    """
    pages = extract_pages_from_pdf(source, filename=filename)
    return "\n\n".join(page["text"].strip() for page in pages)


def get_pdf_metadata(
    source: Union[str, Path, bytes, bytearray],
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Return summary metadata for a PDF document (useful for UI display).

    Args:
        source: File path (`str` or `Path`) or raw PDF `bytes`.
        filename: Optional display name when passing bytes.

    Returns:
        Dictionary containing filename, total_pages, readable_pages,
        total_characters, and file_size_kb.
    """
    doc, doc_name, size_bytes = _open_pdf_document(source, filename=filename)

    total_pages = 0
    readable_pages = 0
    total_characters = 0

    with doc:
        if doc.needs_pass:
            raise PDFProcessingError(
                f"The PDF '{doc_name}' is password-protected. Please unlock it before uploading."
            )
        total_pages = len(doc)
        for page in doc:
            text = (page.get_text("text") or "").strip()
            if text:
                readable_pages += 1
                total_characters += len(text)

    return {
        "filename": doc_name,
        "total_pages": total_pages,
        "readable_pages": readable_pages,
        "total_characters": total_characters,
        "file_size_kb": round(size_bytes / 1024, 2),
    }

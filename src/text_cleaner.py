"""Text Cleaning and Chunking Module.

Normalizes raw text extracted from PDFs and splits it into overlapping chunks
using LangChain's RecursiveCharacterTextSplitter while preserving metadata
such as source filename and page number.
"""

import re
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )


def clean_text(text: str) -> str:
    """Clean raw PDF text by removing formatting noise and excess whitespace.

    Operations performed:
    1. Normalize Windows/Mac line endings to Unix '\\n'.
    2. Remove invisible control/zero-width characters and non-breaking spaces.
    3. Rejoin words broken across line endings by hyphens (e.g., 'docu-\\nment').
    4. Collapse repeated spaces/tabs on each line into a single space.
    5. Collapse 3+ consecutive blank lines into a single paragraph break ('\\n\\n').

    Args:
        text: Raw text string extracted from a PDF page.

    Returns:
        Cleaned, normalized text string.
    """
    if not isinstance(text, str):
        raise ValueError(f"Expected text to be a str, got {type(text).__name__}.")

    if not text.strip():
        return ""

    # Normalize line endings
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces with regular spaces and strip invisible chars
    cleaned = cleaned.replace("\xa0", " ")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b\ufeff]", "", cleaned)

    # Rejoin hyphenated words split across a line break (e.g., "architec-\nture")
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)

    # Collapse multiple spaces/tabs per line and trim line edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Preserve paragraph breaks while collapsing excessive empty lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split a text string into overlapping chunks using RecursiveCharacterTextSplitter.

    Args:
        text: Input text (cleaned automatically before splitting).
        chunk_size: Maximum character length of each chunk.
        chunk_overlap: Number of overlapping characters shared by adjacent chunks.

    Returns:
        List of text chunk strings.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    cleaned = clean_text(text)
    if not cleaned:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(cleaned)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def chunk_pdf_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Clean and split extracted PDF pages into chunks with preserved metadata.

    Args:
        pages: List of page dicts produced by `extract_pages_from_pdf()`, each
            containing at least 'page_number', 'text', and 'source'.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of chunk dictionaries, each containing:
        - chunk_id: Deterministic unique ID (e.g., 'report.pdf_p1_c0')
        - chunk_index: Global 0-based index across the document
        - text: Cleaned chunk text
        - source: PDF filename
        - page_number: 1-based page number from the source PDF
        - char_count: Character length of the chunk
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    if not pages:
        return []

    chunked_documents: List[Dict[str, Any]] = []
    global_index = 0

    for page in pages:
        raw_text = page.get("text", "")
        page_number = page.get("page_number", 1)
        source = page.get("source", "unknown.pdf")

        page_chunks = split_text_into_chunks(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for local_index, chunk_text in enumerate(page_chunks):
            chunked_documents.append(
                {
                    "chunk_id": f"{source}_p{page_number}_c{local_index}",
                    "chunk_index": global_index,
                    "text": chunk_text,
                    "source": source,
                    "page_number": page_number,
                    "char_count": len(chunk_text),
                }
            )
            global_index += 1

    return chunked_documents

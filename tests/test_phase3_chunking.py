"""Phase 3 Verification Tests: Text Cleaning and Chunking.

Tests whitespace/hyphen normalization, recursive text splitting, chunk overlap,
metadata preservation across pages, and integration with Phase 2 extraction.
"""

from pathlib import Path

import pymupdf
import pytest

from src.pdf_processor import extract_pages_from_pdf
from src.text_cleaner import (
    chunk_pdf_pages,
    clean_text,
    split_text_into_chunks,
)


def test_clean_text_removes_noise_and_normalizes_whitespace():
    """Verify cleaning fixes line endings, hyphens, tabs, and excess spaces."""
    raw = (
        "  Hello\t\tWorld\u200b!\r\n"
        "This is infor-\nmation\xa0with   extra spaces.\n\n\n\n"
        "Second paragraph.   "
    )

    cleaned = clean_text(raw)

    assert "\r" not in cleaned
    assert "\t" not in cleaned
    assert "\u200b" not in cleaned
    assert "\xa0" not in cleaned
    assert "information with extra spaces." in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned == "Hello World!\nThis is information with extra spaces.\n\nSecond paragraph."


def test_clean_text_empty_and_invalid_input():
    """Verify clean_text handles blank strings and rejects non-string inputs."""
    assert clean_text("   \n\t  ") == ""
    with pytest.raises(ValueError, match="Expected text to be a str"):
        clean_text(123)  # type: ignore[arg-type]


def test_split_text_into_chunks_respects_size_and_overlap():
    """Verify chunks obey max size and retain overlapping context between neighbors."""
    sentences = [f"Sentence number {i} explains a specific RAG concept clearly." for i in range(1, 15)]
    text = " ".join(sentences)

    chunks = split_text_into_chunks(text, chunk_size=150, chunk_overlap=40)

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk) <= 150

    # Check that consecutive chunks share overlapping words/characters
    for idx in range(len(chunks) - 1):
        tail_words = chunks[idx].split()[-3:]
        assert any(word in chunks[idx + 1] for word in tail_words)


def test_split_text_invalid_chunk_parameters():
    """Verify invalid chunk_size or chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="greater than 0"):
        split_text_into_chunks("Some text", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="cannot be negative"):
        split_text_into_chunks("Some text", chunk_size=100, chunk_overlap=-5)

    with pytest.raises(ValueError, match="must be smaller than chunk_size"):
        split_text_into_chunks("Some text", chunk_size=100, chunk_overlap=100)


def test_chunk_pdf_pages_preserves_metadata():
    """Verify chunk_pdf_pages preserves source, page numbers, and unique IDs."""
    pages = [
        {
            "page_number": 1,
            "source": "guide.pdf",
            "text": " ".join([f"Page one item {i}." for i in range(30)]),
        },
        {
            "page_number": 2,
            "source": "guide.pdf",
            "text": "   \u200b  ",  # Becomes empty after cleaning -> should be skipped
        },
        {
            "page_number": 3,
            "source": "guide.pdf",
            "text": "Page three conclusion about vector databases.",
        },
    ]

    chunks = chunk_pdf_pages(pages, chunk_size=120, chunk_overlap=25)

    assert len(chunks) >= 3
    assert chunks[0]["source"] == "guide.pdf"
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["char_count"] == len(chunks[0]["text"])

    # Confirm page 2 was skipped and page 3 metadata is preserved
    page_numbers = {c["page_number"] for c in chunks}
    assert page_numbers == {1, 3}

    # Confirm all chunk_ids are unique and chunk_index is sequential
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_phase2_to_phase3_integration(tmp_path: Path):
    """Verify end-to-end flow from PDF extraction (Phase 2) to chunking (Phase 3)."""
    pdf_path = tmp_path / "rag_intro.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Retrieval-Augmented   Generation (RAG) combines\n\n\n"
        "information retrieval with Large Language Models.\n"
        "Chunking splits long docu-\nments into small pieces.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Overlap helps preserve context across chunk boundaries so answers stay complete.",
    )
    doc.save(pdf_path)
    doc.close()

    pages = extract_pages_from_pdf(pdf_path)
    chunks = chunk_pdf_pages(pages, chunk_size=100, chunk_overlap=20)

    assert len(chunks) >= 2
    assert any("documents" in c["text"] for c in chunks)
    assert chunks[-1]["page_number"] == 2
    assert chunks[-1]["source"] == "rag_intro.pdf"

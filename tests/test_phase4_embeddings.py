"""Phase 4 Verification Tests: Embeddings Generation.

Tests CPU-based Sentence Transformers model loading, caching, vector dimensions,
normalization, semantic similarity, error handling, and Phase 2->3->4 flow.
"""

import math
from pathlib import Path

import pymupdf
import pytest

from src.embeddings import (
    EmbeddingError,
    embed_chunks,
    generate_embedding,
    generate_embeddings,
    get_embedding_dimension,
    load_embedding_model,
)
from src.pdf_processor import extract_pages_from_pdf
from src.text_cleaner import chunk_pdf_pages


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)


def test_load_embedding_model_cached():
    """Verify the embedding model loads on CPU and reuses the cached instance."""
    model_first = load_embedding_model()
    model_second = load_embedding_model()
    assert model_first is model_second


def test_get_embedding_dimension():
    """Verify all-MiniLM-L6-v2 produces 384-dimensional embeddings."""
    assert get_embedding_dimension() == 384


def test_generate_embedding_single_text():
    """Verify a single text produces a normalized 384-float vector."""
    vector = generate_embedding("Retrieval-Augmented Generation improves factual accuracy.")

    assert isinstance(vector, list)
    assert len(vector) == 384
    assert all(isinstance(val, float) for val in vector)

    # Normalized embeddings have an L2 norm (length) very close to 1.0
    l2_norm = math.sqrt(sum(val * val for val in vector))
    assert math.isclose(l2_norm, 1.0, rel_tol=1e-4)


def test_generate_embeddings_semantic_similarity():
    """Verify semantically similar sentences have higher similarity than unrelated ones."""
    texts = [
        "How can I reset my account password?",
        "Steps to recover or change your login password.",
        "Chocolate cake recipes usually require flour and sugar.",
    ]
    vectors = generate_embeddings(texts)

    assert len(vectors) == 3
    sim_related = _cosine_similarity(vectors[0], vectors[1])
    sim_unrelated = _cosine_similarity(vectors[0], vectors[2])

    assert sim_related > sim_unrelated
    assert sim_related > 0.5


def test_embed_chunks_preserves_metadata_and_immutability():
    """Verify embed_chunks attaches embeddings without mutating original dicts."""
    chunks = [
        {
            "chunk_id": "doc.pdf_p1_c0",
            "chunk_index": 0,
            "text": "Python is widely used in machine learning.",
            "source": "doc.pdf",
            "page_number": 1,
            "char_count": 42,
        },
        {
            "chunk_id": "doc.pdf_p2_c0",
            "chunk_index": 1,
            "text": "ChromaDB stores vector embeddings locally.",
            "source": "doc.pdf",
            "page_number": 2,
            "char_count": 42,
        },
    ]

    embedded = embed_chunks(chunks)

    assert len(embedded) == 2
    assert "embedding" not in chunks[0]  # Original input unchanged
    assert len(embedded[0]["embedding"]) == 384
    assert embedded[1]["source"] == "doc.pdf"
    assert embedded[1]["page_number"] == 2
    assert embedded[1]["chunk_id"] == "doc.pdf_p2_c0"


def test_empty_and_invalid_inputs():
    """Verify empty inputs and invalid model names are handled cleanly."""
    assert generate_embeddings([]) == []
    assert embed_chunks([]) == []

    with pytest.raises(ValueError, match="non-empty string"):
        generate_embedding("   ")

    with pytest.raises(ValueError, match="index 1"):
        generate_embeddings(["Valid text", ""])

    with pytest.raises(ValueError, match="missing or empty 'text'"):
        embed_chunks([{"chunk_id": "bad", "text": ""}])

    with pytest.raises(EmbeddingError, match="Failed to load"):
        load_embedding_model(model_name="nonexistent/invalid-model-xyz-12345")


def test_phase2_to_phase4_integration(tmp_path: Path):
    """Verify end-to-end flow from PDF extraction -> chunking -> embedding."""
    pdf_path = tmp_path / "ai_notes.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Sentence Transformers converts text into dense semantic vectors on CPU.",
    )
    doc.save(pdf_path)
    doc.close()

    pages = extract_pages_from_pdf(pdf_path)
    chunks = chunk_pdf_pages(pages, chunk_size=200, chunk_overlap=30)
    embedded_chunks = embed_chunks(chunks)

    assert len(embedded_chunks) == 1
    assert embedded_chunks[0]["source"] == "ai_notes.pdf"
    assert len(embedded_chunks[0]["embedding"]) == 384

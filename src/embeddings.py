"""Embeddings Generation Module.

Loads a lightweight CPU-friendly Sentence Transformers model and converts text
chunks (and user queries) into dense numerical vector embeddings.
"""

from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL_NAME


class EmbeddingError(Exception):
    """Custom exception raised when loading the model or generating embeddings fails."""


# Simple in-memory cache so the embedding model is loaded only once per process.
_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    device: str = "cpu",
) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model on the specified device.

    Args:
        model_name: Hugging Face / Sentence Transformers model name
            (default: 'all-MiniLM-L6-v2').
        device: Computation device ('cpu' by default for Ubuntu without GPU).

    Returns:
        Loaded SentenceTransformer model instance.

    Raises:
        EmbeddingError: If the model name is invalid or cannot be loaded.
    """
    if not model_name or not isinstance(model_name, str):
        raise EmbeddingError("Embedding model name must be a non-empty string.")

    cache_key = f"{model_name}::{device}"
    if cache_key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[cache_key] = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{model_name}' on '{device}': {exc}"
            ) from exc

    return _MODEL_CACHE[cache_key]


def get_embedding_dimension(model_name: str = EMBEDDING_MODEL_NAME) -> int:
    """Return the vector dimension size produced by the embedding model."""
    model = load_embedding_model(model_name=model_name)
    dimension = model.get_embedding_dimension()
    if dimension is None:
        raise EmbeddingError(f"Could not determine embedding dimension for '{model_name}'.")
    return int(dimension)


def generate_embedding(
    text: str,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> List[float]:
    """Convert a single text string into a normalized embedding vector.

    Args:
        text: Non-empty text string (e.g., a user question or single chunk).
        model_name: Sentence Transformers model name.

    Returns:
        List of floats representing the semantic vector (length 384 for MiniLM).

    Raises:
        ValueError: If text is not a non-empty string.
        EmbeddingError: If embedding generation fails.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text for embedding must be a non-empty string.")

    vectors = generate_embeddings([text], model_name=model_name)
    return vectors[0]


def generate_embeddings(
    texts: List[str],
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 32,
) -> List[List[float]]:
    """Convert a list of text strings into normalized embedding vectors in batches.

    Args:
        texts: List of non-empty text strings.
        model_name: Sentence Transformers model name.
        batch_size: Number of texts encoded per batch on CPU.

    Returns:
        List of embedding vectors (each vector is a list of floats).

    Raises:
        ValueError: If texts is not a list or contains empty/non-string items.
        EmbeddingError: If encoding fails.
    """
    if not isinstance(texts, list):
        raise ValueError(f"Expected a list of strings, got {type(texts).__name__}.")

    if not texts:
        return []

    for index, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Text at index {index} must be a non-empty string.")

    model = load_embedding_model(model_name=model_name)

    try:
        # normalize_embeddings=True scales vectors to unit length (L2 norm = 1),
        # making cosine similarity fast and consistent for vector search.
        embeddings_array = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in embeddings_array]
    except Exception as exc:
        raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc


def embed_chunks(
    chunks: List[Dict[str, Any]],
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """Generate and attach vector embeddings to a list of Phase 3 chunk dicts.

    Args:
        chunks: List of chunk dictionaries from `chunk_pdf_pages()`, each
            containing a non-empty 'text' field.
        model_name: Sentence Transformers model name.
        batch_size: Number of chunks encoded per batch.

    Returns:
        New list of chunk dictionaries, each including an 'embedding' key
        with its list of floats.
    """
    if not chunks:
        return []

    texts = []
    for index, chunk in enumerate(chunks):
        text = chunk.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk at index {index} has missing or empty 'text'.")
        texts.append(text)

    vectors = generate_embeddings(texts, model_name=model_name, batch_size=batch_size)

    embedded_chunks: List[Dict[str, Any]] = []
    for chunk, vector in zip(chunks, vectors):
        enriched = dict(chunk)
        enriched["embedding"] = vector
        embedded_chunks.append(enriched)

    return embedded_chunks

"""Configuration Settings for AI PDF Chatbot.

This module centralizes all environment variables, file paths, model configurations,
and default hyperparameters used across the RAG pipeline.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory: root of the project (AI-chatbot/)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env file located at the project root
load_dotenv(dotenv_path=BASE_DIR / ".env")

# ------------------------------------------------------------------------------
# Google Gemini API Configuration
# ------------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# ------------------------------------------------------------------------------
# Embedding Model Configuration
# ------------------------------------------------------------------------------
# all-MiniLM-L6-v2 is a lightweight, 384-dimensional model optimized for CPU inference
EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

# ------------------------------------------------------------------------------
# ChromaDB (Vector Store) Configuration
# ------------------------------------------------------------------------------
CHROMA_PERSIST_DIR: Path = BASE_DIR / "data" / "chroma_db"
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "pdf_rag_collection")

# ------------------------------------------------------------------------------
# Document Chunking Parameters
# ------------------------------------------------------------------------------
# CHUNK_SIZE: Maximum characters per chunk
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
# CHUNK_OVERLAP: Number of characters shared between consecutive chunks
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

# ------------------------------------------------------------------------------
# Retrieval Configuration
# ------------------------------------------------------------------------------
# TOP_K_RESULTS: Number of most similar chunks to retrieve for each user query
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "4"))

# ------------------------------------------------------------------------------
# File Storage & PDF Validation Settings
# ------------------------------------------------------------------------------
SAMPLE_PDFS_DIR: Path = BASE_DIR / "data" / "sample_pdfs"
UPLOADED_PDFS_DIR: Path = BASE_DIR / "data" / "uploaded_pdfs"
MAX_PDF_SIZE_MB: int = int(os.getenv("MAX_PDF_SIZE_MB", "50"))

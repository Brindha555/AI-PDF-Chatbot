"""Phase 1 Verification Tests.

Validates project structure, configuration files, environment settings,
and critical package installations.
"""

from pathlib import Path
import pytest


def test_directory_structure():
    """Verify that all core project folders exist."""
    base_dir = Path(__file__).resolve().parent.parent
    expected_dirs = [
        base_dir / "config",
        base_dir / "src",
        base_dir / "tests",
        base_dir / "data",
        base_dir / "data" / "sample_pdfs",
        base_dir / "data" / "uploaded_pdfs",
        base_dir / "data" / "chroma_db",
    ]
    for directory in expected_dirs:
        assert directory.exists(), f"Directory missing: {directory}"
        assert directory.is_dir(), f"Path is not a directory: {directory}"


def test_required_files_exist():
    """Verify that all Phase 1 files exist."""
    base_dir = Path(__file__).resolve().parent.parent
    expected_files = [
        base_dir / ".gitignore",
        base_dir / ".env.example",
        base_dir / "requirements.txt",
        base_dir / "README.md",
        base_dir / "config" / "__init__.py",
        base_dir / "config" / "settings.py",
        base_dir / "src" / "__init__.py",
        base_dir / "tests" / "__init__.py",
    ]
    for file_path in expected_files:
        assert file_path.exists(), f"Required file missing: {file_path}"
        assert file_path.is_file(), f"Path is not a file: {file_path}"


def test_config_settings_defaults():
    """Verify that settings can be imported and load reasonable defaults."""
    from config import settings

    assert settings.BASE_DIR.exists()
    assert settings.EMBEDDING_MODEL_NAME == "all-MiniLM-L6-v2"
    assert settings.CHUNK_SIZE > 0
    assert settings.CHUNK_OVERLAP > 0
    assert settings.CHUNK_OVERLAP < settings.CHUNK_SIZE
    assert settings.TOP_K_RESULTS > 0
    assert settings.CHROMA_COLLECTION_NAME == "pdf_rag_collection"


def test_gitignore_protects_secrets():
    """Verify that .gitignore contains entries for sensitive files and virtual environments."""
    base_dir = Path(__file__).resolve().parent.parent
    gitignore_path = base_dir / ".gitignore"
    content = gitignore_path.read_text(encoding="utf-8")

    assert ".env" in content, ".env must be ignored in .gitignore"
    assert "venv" in content, "venv must be ignored in .gitignore"
    assert "__pycache__" in content, "__pycache__ must be ignored in .gitignore"


def test_core_dependencies_importable():
    """Verify that core libraries required for the RAG chatbot are importable."""
    import fitz  # PyMuPDF
    import streamlit
    import chromadb
    import sentence_transformers
    import dotenv
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    assert fitz is not None
    assert streamlit is not None
    assert chromadb is not None
    assert sentence_transformers is not None
    assert dotenv is not None
    assert RecursiveCharacterTextSplitter is not None

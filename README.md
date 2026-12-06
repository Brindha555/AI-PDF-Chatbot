# AI PDF Chatbot – RAG-Based Document Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system built in Python that enables users to upload PDF documents and have natural, accurate, context-grounded conversations with them using Google Gemini and local semantic vector search.

---

## 📖 Project Overview

Large Language Models (LLMs) have vast general knowledge but cannot access private or newly uploaded documents on their own. They also tend to "hallucinate" (invent plausible-sounding but false facts) when asked about information outside their training set.

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline to solve these issues:
1. **Document Grounding**: Questions are answered strictly using retrieved text chunks extracted from uploaded PDFs.
2. **Hallucination Prevention**: If the uploaded PDF does not contain the answer, the model explicitly acknowledges it cannot find the information.
3. **Privacy & Efficiency**: Text embeddings are computed locally on CPU using Sentence Transformers, stored in a local ChromaDB vector database without requiring dedicated GPU or cloud vector hosting.

---

## 🏛️ System Architecture

```text
+---------------------------------------------------------------------------------+
|                                 USER INTERFACE                                  |
|                             (Streamlit Web App)                                 |
+------------------------+------------------------------------+-------------------+
                         |                                    ^
        Uploads PDF      |                                    | Delivers Answer
                         v                                    |
+------------------------+-------------+       +--------------+-------------------+
|      PHASE 2: PDF TEXT EXTRACTION    |       |      PHASE 7 & 8: GEMINI LLM     |
|         (PyMuPDF / fitz)             |       |     Augmented Prompt + Context   |
+------------------------+-------------+       +--------------+-------------------+
                         |                                    ^
        Raw Text         |                                    | Retrieved Top-K
                         v                                    | Relevant Chunks
+------------------------+-------------+                      |
|    PHASE 3: TEXT CLEANING & CHUNKING |       +--------------+-------------------+
|  (RecursiveCharacterTextSplitter)   |       |   PHASE 6: SEMANTIC RETRIEVAL    |
+------------------------+-------------+       |    Cosine Similarity Search      |
                         |                     +--------------+-------------------+
        Clean Chunks     |                                    ^
                         v                                    | Query Vector
+------------------------+-------------+                      |
|     PHASE 4: EMBEDDING GENERATION    |       +--------------+-------------------+
|  (Sentence Transformers: MiniLM-L6)  | ----> |     User Question Embedding      |
+------------------------+-------------+       +----------------------------------+
                         |                                    ^
        Vectors (384-d)  |                                    | User Question
                         v                                    |
+------------------------+------------------------------------+-------------------+
|                     PHASE 5: VECTOR DATABASE (ChromaDB)                         |
|                 Stores Chunks + Metadata + Embeddings                           |
+---------------------------------------------------------------------------------+
```

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.12+ | Core programming language |
| **Frontend** | Streamlit | Clean, interactive web UI with chat interface |
| **PDF Extraction** | PyMuPDF (`pymupdf`) | Fast, accurate multi-page PDF text extraction |
| **Text Chunking** | LangChain Text Splitters | Context-preserving recursive character splitting |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Lightweight, CPU-optimized dense semantic vectors |
| **Vector Database** | ChromaDB | Local, persistent vector store for similarity search |
| **Language Model** | Google Gemini API (`gemini-2.5-flash`) | Context-guided answer generation |
| **Configuration** | `python-dotenv` | Secure API key and environment management |
| **Testing** | `pytest` | Automated unit and integration testing |

---

## 📁 Project Directory Structure

```text
AI-chatbot/
│
├── config/                     # Configuration management
│   ├── __init__.py             # Makes config a Python package
│   └── settings.py             # Centralized settings, constants, and env variables
│
├── src/                        # Core application source code
│   ├── __init__.py             # Makes src a Python package
│   ├── pdf_processor.py        # [Phase 2] PyMuPDF PDF text extraction
│   ├── text_cleaner.py         # [Phase 3] Text cleaning and recursive chunking
│   ├── embeddings.py           # [Phase 4] Sentence Transformers vector generation
│   ├── vector_store.py         # [Phase 5 & 6] ChromaDB indexing & semantic search
│   ├── llm_client.py           # [Phase 7] Gemini API integration & prompt templating
│   └── rag_pipeline.py         # [Phase 8] Complete end-to-end RAG orchestrator
│
├── tests/                      # Automated test suite
│   ├── __init__.py             # Makes tests a Python package
│   └── test_phase1_setup.py    # Verification tests for project setup and packages
│
├── data/                       # Local data storage (managed via .gitignore)
│   ├── sample_pdfs/            # Sample documents used for local testing
│   ├── uploaded_pdfs/          # Temporary storage for user-uploaded documents
│   └── chroma_db/              # Persistent ChromaDB vector database files
│
├── .env.example                # Template for required environment variables
├── .gitignore                  # Git rules ignoring venv, secrets, and caches
├── requirements.txt            # Documented project dependencies
├── app.py                      # [Phase 9] Streamlit web application
└── README.md                   # Project overview, architecture, and documentation
```

---

## 🚀 Setup & Installation (Ubuntu / Linux)

### 1. Prerequisites
- Ubuntu 20.04 LTS or newer
- Python 3.10+ (Python 3.12 recommended)
- Git

### 2. Clone the Repository
```bash
git clone <repository-url>
cd AI-chatbot
```

### 3. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for CPU systems**: The embedding model runs efficiently on CPU without requiring an NVIDIA GPU or CUDA drivers.

### 5. Configure Environment Variables
Copy `.env.example` to `.env` and insert your Google Gemini API key:
```bash
cp .env.example .env
nano .env  # or open in your favorite code editor
```

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 6. Verify Project Setup
Run the automated test suite to ensure all dependencies and configurations are healthy:
```bash
pytest tests/test_phase1_setup.py -v
```

---

## 🗺️ Project Development Roadmap

- [x] **Phase 1: Project Setup and Architecture** (Completed)
- [x] **Phase 2: PDF Upload and Text Extraction** (Completed)
- [x] **Phase 3: Text Cleaning and Chunking** (Completed)
- [x] **Phase 4: Embeddings Generation** (Completed)
- [ ] **Phase 5: Vector Database Integration**
- [ ] **Phase 6: Semantic Search and Retrieval**
- [ ] **Phase 7: Gemini API Integration**
- [ ] **Phase 8: Complete RAG Pipeline**
- [ ] **Phase 9: Streamlit User Interface**
- [ ] **Phase 10: Testing, Error Handling and Optimization**
- [ ] **Phase 11: GitHub and Deployment**

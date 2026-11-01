# RAG Pipeline

A production-ready Retrieval-Augmented Generation (RAG) system for document question answering.

Upload documents (PDF, DOCX, Markdown, Text), chunk them with sentence-aware boundaries, embed them, store them in a persistent SQLite vector database, and perform hybrid search (dense embeddings + BM25 keyword search via Reciprocal Rank Fusion) with grounded Gemini answers.

## Features

- **FastAPI backend** with `/docs`, `/health`, `/stats`, async `/documents` ingestion, `/documents/{id}/status` polling, and `/chat` / `/search` endpoints
- **Streamlit UI** for async upload, interactive chat, and semantic/hybrid search
- **Multi-Format Parsers** supporting PDF, DOCX, TXT, Markdown, CSV, JSON, and LOG files
- **Sentence & Boundary-Aware Chunking** with configurable size and overlap
- **Hybrid Retrieval** combining dense vector embeddings (`sentence-transformers`) and sparse keyword retrieval (`BM25`) via Reciprocal Rank Fusion (RRF)
- **Persistent SQLite Vector Store** with batch vectorized NumPy operations (no external C++ build dependencies on Windows)
- **Non-blocking Async Ingestion** using FastAPI background tasks and status polling
- **Gemini LLM answers** with automated citations and grounded extractive fallback when running offline or without an API key
- **Full Pytest Test Suite** (44 tests) covering parsers, chunking, BM25, embeddings, vector store, pipeline, and API flows

## Setup

```powershell
cd c:\Users\tsaty\Downloads\RAG\RAG-Pipeline
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

Optional environment file:

```powershell
Copy-Item .env.example .env
```

Add your `GEMINI_API_KEY` to `.env` to enable generated answers.

## Run

Start the FastAPI backend:

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

Open interactive API docs at `http://127.0.0.1:8000/docs`.

Start the Streamlit UI in another terminal:

```powershell
streamlit run streamlit_app.py
```

Open the UI in your browser at `http://localhost:8501`.

## Tests

Run the full pytest suite:

```powershell
python -m pytest -v
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | Upload and asynchronously index a document (PDF, DOCX, TXT, MD) |
| `GET` | `/documents/{id}/status`| Poll background ingestion status (pending, processing, completed, failed) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document and all its chunks |
| `POST` | `/chat` | Ask a grounded question with history and citation support |
| `POST` | `/search` | Hybrid search (dense vector + BM25) across stored chunks |
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Vector store and model statistics |

## How it works

1. Documents (PDF, Word DOCX, Markdown, Text) are parsed into logical pages and sections.
2. Text is split into overlapping chunks respecting sentence, paragraph, and punctuation boundaries.
3. Chunks are embedded and stored in an atomic SQLite database.
4. Queries run **Hybrid Retrieval**: dense vectors fetch semantic candidates, and BM25 scores keyword matches; the rankings are fused using Reciprocal Rank Fusion (RRF).
5. The LLM generates grounded answers with inline citations `[1]`, `[2]`, or falls back to an extractive response if Gemini is not configured.

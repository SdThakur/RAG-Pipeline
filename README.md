# RAG MVP

Small Retrieval-Augmented Generation app for PDF question answering.

Upload a PDF, chunk it, embed it, store it in a local vector store, and ask questions through FastAPI or Streamlit. The project is intentionally lightweight and runs locally on Windows without a native vector-store build step.

## What’s included

- FastAPI backend with `/docs`, `/health`, `/stats`, and document/chat endpoints
- Streamlit UI for upload, chat, and search
- PDF parsing with `pypdf`
- Recursive chunking with overlap
- Embeddings via `sentence-transformers`
- Local persistent vector store with cosine similarity search
- Gemini answers, with a fallback mode when no API key is configured
- Pytest coverage for the core pipeline

## Setup

```powershell
cd c:\Users\tsaty\Downloads\rag_mvp\rag_mvp
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

Optional environment file:

```powershell
Copy-Item .env.example .env
```

Add `GEMINI_API_KEY` to `.env` if you want generated answers.

## Run

Start the backend:

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

Open the API docs at `http://127.0.0.1:8000/docs`.

Start the UI in another terminal:

```powershell
streamlit run streamlit_app.py
```

Open the UI at `http://localhost:8501`.

## Tests

```powershell
python -m pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | Upload and index a PDF |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document |
| `POST` | `/chat` | Ask a grounded question |
| `POST` | `/search` | Search stored chunks |
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Store and model stats |

Example:

```powershell
curl -X POST http://127.0.0.1:8000/documents/upload -F "file=@policy.pdf;type=application/pdf"
```

## How it works

1. The PDF is parsed page by page.
2. Text is split into overlapping chunks.
3. Each chunk is embedded and written to `chroma_data/` as JSON.
4. Queries retrieve the most similar chunks by cosine similarity.
5. The LLM answers from retrieved context, or the app falls back to a grounded extractive response if Gemini is not configured.

## Project layout

```text
rag_mvp/
├── app/
│   ├── api/
│   ├── rag/
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   └── ...
├── streamlit_app.py
├── tests/
├── uploaded_docs/
├── chroma_data/
└── requirements.txt
```

## Notes

- `uploaded_docs/` and `chroma_data/` are created automatically.
- If the embedding model can’t be downloaded, the app falls back to a deterministic local embedder.
- The root URL redirects to `/docs`.

## Next steps

The next useful upgrades would be persistent chat history, auth, background ingestion jobs, and a production database layer.

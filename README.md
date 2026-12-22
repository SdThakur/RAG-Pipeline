# RAG Pipeline

Ask questions about your own documents. Upload PDF, Word or text files, and the app retrieves the most relevant passages with hybrid search (dense embeddings + BM25) and answers with Google Gemini, citing its sources.

It is a FastAPI backend with a Streamlit UI, and it stores everything locally in SQLite. It is built for local use, not as a hardened service (see [Limitations](#limitations)).

![Search tab of the Streamlit UI, showing a passage found in a sample travel policy](docs/screenshot.png)

## Features

- **Upload and index** PDF, DOCX, TXT, Markdown, RST, CSV, JSON and LOG files in the background, with status polling
- **Boundary-aware chunking** that prefers to split at paragraphs and sentences
- **Hybrid retrieval**: dense and BM25 keyword rankings combined with Reciprocal Rank Fusion (RRF)
- **Cited answers** from Gemini, or the retrieved passages when no API key is set
- **Persistent vector store** in SQLite with NumPy similarity search, so no vector database to install

## Quick start

You need Python 3.11, 3.12 or 3.13. The pinned dependencies do not install on 3.14.

```bash
git clone https://github.com/SdThakur/RAG-Pipeline.git
cd RAG-Pipeline
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Or in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

To get generated answers, copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Search works without it.

Start the backend:

```bash
python -m uvicorn app.main:app --port 8000
```

In a second terminal, with the environment activated, start the UI:

```bash
streamlit run streamlit_app.py
```

The UI is at <http://localhost:8501> and the interactive API docs are at <http://localhost:8000/docs>.

The first run downloads the `all-MiniLM-L6-v2` embedding model from Hugging Face. If the model cannot be loaded, the app falls back to a simple hashing embedder that is only good for testing; the UI shows a warning when this happens.

## How it works

```
upload -> parse -> chunk -> embed -> SQLite
question -> dense ranking + BM25 ranking -> RRF -> top passages -> Gemini -> cited answer
```

1. Files are parsed into pages. PDFs keep their page numbers; other formats are split into sections of about 2,000 characters.
2. Each page is split into chunks of about 800 characters with 150 characters of overlap.
3. Chunks are embedded and stored in SQLite.
4. For each query, dense search and BM25 each rank **every chunk in scope**. The top candidates from both are fused with RRF, so an exact term such as an error code can be found even when dense search ranks it low.
5. Gemini answers using only the retrieved passages and cites them as `[1]`, `[2]`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | Upload a document and index it in the background |
| `GET` | `/documents/{id}/status` | Ingestion status: pending, processing, completed or failed |
| `GET` | `/documents` | List indexed documents (ID and chunk count) |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/chat` | Ask a question, optionally with history and a document filter |
| `POST` | `/search` | Hybrid search without generating an answer |
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Index and model status |

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "meal allowance", "top_k": 4}'
```

## Configuration

Set these in `.env` or as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | unset | Enables generated answers |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model used for answers |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | sentence-transformers model. Re-index your documents after changing it |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunking, in characters |
| `TOP_K` | `4` | Passages retrieved per question |
| `SIMILARITY_THRESHOLD` | `0.0` | Minimum cosine similarity for a passage |
| `ENABLE_HYBRID_SEARCH` | `true` | Set to `false` for dense search only |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |

The UI reads the backend address from `RAG_API_BASE` (default `http://localhost:8000`).

## Evaluation

Retrieval measured on the [SciFact](https://github.com/allenai/scifact) dev set: 188 claims with labelled evidence, searched against 5,183 abstracts (13,775 chunks), on a CPU.

| Method | Hit rate, 4 passages | MRR@10 | Time per query |
|---|---|---|---|
| Dense | 0.862 | 0.758 | about 150 ms |
| Hybrid | 0.883 | 0.815 | about 300 ms |

- "Hit rate" is the share of claims where an evidence abstract is among the 4 passages returned. MRR@10 was measured with `top_k=30`.
- Hybrid search scored higher than dense search alone, at about twice the query time.
- Letting BM25 rank every chunk, rather than only re-rank the dense candidates, did not improve this benchmark (hit rate 0.899 to 0.883, MRR@10 0.826 to 0.815). It was changed so that exact-term matches are not lost, which SciFact does not measure separately.

To reproduce the Dense and Hybrid rows, download the data and run [`evaluate.py`](evaluate.py):

```bash
curl -LO https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
tar -xzf data.tar.gz
python evaluate.py data
```

It builds its own temporary index, so your documents are not touched. Times depend on your machine.

## Tests

```bash
python -m pytest
```

47 tests cover the parsers, chunking, BM25, embeddings, vector store, pipeline and API.

## Limitations

- No authentication, and CORS allows any origin. Do not expose the backend to untrusted networks.
- Ingestion status is kept in memory and is lost when the backend restarts.
- Every query scores every chunk, so it slows down as the collection grows.
- Chunk overlap is cut by character count, so it can start in the middle of a word.
- Scanned or image-only PDFs are not supported (no OCR).

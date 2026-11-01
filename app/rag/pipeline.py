"""
Pipeline orchestration:
  - ingest_document(): parse any supported file, chunk, embed, and index it
  - ingest_pdf(): backward-compatible alias for ingest_document()
  - ask(): retrieve relevant chunks for a question and generate an answer
"""

import logging
import uuid
from pathlib import Path
from typing import Any

from app.config import settings
from app.rag.chunking import chunk_page_text
from app.rag.llm import generate_answer
from app.rag.parsers import DocumentParserError, parse_document
from app.rag.vectorstore import add_chunks, delete_document, query

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    pass


def ingest_document(file_path: Path, original_filename: str, document_id: str | None = None) -> dict[str, Any]:
    """
    Parse, chunk, embed, and index any supported document format.

    Supported formats include: PDF, DOCX, TXT, MD, Markdown, CSV, JSON, LOG.
    Returns a summary dict with document_id, page_count, and chunk_count.
    """
    document_id = document_id or str(uuid.uuid4())

    try:
        parsed_doc = parse_document(file_path, original_filename)
    except DocumentParserError as exc:
        raise IngestionError(str(exc)) from exc
    except Exception as exc:
        raise IngestionError(f"Failed to parse document: {exc}") from exc

    all_chunks = []
    for page in parsed_doc.pages:
        base_metadata = {
            "document_id": document_id,
            "source_file": original_filename,
            "page": page.page_number,
        }
        page_chunks = chunk_page_text(
            page.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            base_metadata=base_metadata,
        )
        all_chunks.extend(page_chunks)

    if not all_chunks:
        raise IngestionError("No extractable text found in document")

    stored = add_chunks(all_chunks)

    return {
        "document_id": document_id,
        "filename": original_filename,
        "file_size": file_path.stat().st_size if file_path.exists() else 0,
        "page_count": parsed_doc.page_count,
        "chunk_count": stored,
    }


def ingest_pdf(file_path: Path, original_filename: str, document_id: str | None = None) -> dict[str, Any]:
    """Backward-compatible wrapper for ingest_document."""
    return ingest_document(file_path, original_filename, document_id)


def remove_document(document_id: str) -> int:
    return delete_document(document_id)


def ask(
    question: str,
    document_ids: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """
    Retrieve relevant chunks for `question` (optionally scoped to specific
    document_ids) and generate a grounded answer.
    """
    chunks = query(question, top_k=top_k, document_ids=document_ids)
    result = generate_answer(question, chunks, history=history)
    result["retrieved_chunks"] = len(chunks)
    return result

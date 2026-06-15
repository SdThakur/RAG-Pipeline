"""
Pipeline orchestration:
  - ingest_pdf(): parse a PDF page-by-page, chunk, embed, and index it
  - ask(): retrieve relevant chunks for a question and generate an answer
"""

import logging
import uuid
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.config import settings
from app.rag.chunking import chunk_page_text
from app.rag.llm import generate_answer
from app.rag.vectorstore import add_chunks, delete_document, query

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    pass


def ingest_pdf(file_path: Path, original_filename: str, document_id: str | None = None) -> dict[str, Any]:
    """
    Parse, chunk, embed, and index a PDF file.

    Returns a summary dict with document_id, page_count, and chunk_count.
    """
    document_id = document_id or str(uuid.uuid4())

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise IngestionError(f"Failed to parse PDF: {exc}") from exc

    if len(reader.pages) == 0:
        raise IngestionError("PDF has no pages")

    all_chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            logger.warning("Failed to extract text from page %d of %s", page_num, original_filename)
            text = ""

        if not text.strip():
            continue

        base_metadata = {
            "document_id": document_id,
            "source_file": original_filename,
            "page": page_num,
        }
        page_chunks = chunk_page_text(
            text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            base_metadata=base_metadata,
        )
        all_chunks.extend(page_chunks)

    if not all_chunks:
        raise IngestionError("No extractable text found in PDF (it may be scanned/image-only)")

    stored = add_chunks(all_chunks)

    return {
        "document_id": document_id,
        "filename": original_filename,
        "file_size": file_path.stat().st_size,
        "page_count": len(reader.pages),
        "chunk_count": stored,
    }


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

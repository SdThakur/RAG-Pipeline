"""
Document management endpoints: upload (ingest), list, and delete.

For this MVP, only PDF upload is supported. Files are saved to a local
upload directory and processed synchronously (parse -> chunk -> embed ->
index). The recommended production architecture moves this to a background
worker queue (Celery/RQ) so large uploads don't block the request.
"""

import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.config import settings
from app.models import DocumentInfo, DocumentSummary, UploadResponse
from app.rag.pipeline import IngestionError, ingest_pdf, remove_document
from app.rag.vectorstore import get_collection, list_document_ids

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    if file.content_type not in ("application/pdf", "application/x-pdf") and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported in this MVP")

    document_id = str(uuid.uuid4())
    dest_path: Path = settings.upload_dir / f"{document_id}.pdf"

    size = 0
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        with dest_path.open("wb") as out_file:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum size of {settings.max_upload_mb} MB",
                    )
                out_file.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    try:
        result = ingest_pdf(dest_path, original_filename=file.filename, document_id=document_id)
    except IngestionError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.exception("Unexpected error ingesting %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to process document") from exc

    return UploadResponse(
        status="indexed",
        document=DocumentSummary(
            document_id=result["document_id"],
            filename=result["filename"],
            page_count=result["page_count"],
            chunk_count=result["chunk_count"],
        ),
    )


@router.get("", response_model=list[DocumentInfo])
async def list_documents():
    """List indexed documents (document_id + chunk count)."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    all_meta = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in all_meta.get("metadatas", []):
        if meta and "document_id" in meta:
            counts[meta["document_id"]] = counts.get(meta["document_id"], 0) + 1

    return [DocumentInfo(document_id=doc_id, chunk_count=count) for doc_id, count in counts.items()]


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document_endpoint(document_id: str):
    if document_id not in list_document_ids():
        raise HTTPException(status_code=404, detail="Document not found")

    deleted_chunks = remove_document(document_id)

    # Remove the stored file if present (best-effort).
    file_path = settings.upload_dir / f"{document_id}.pdf"
    file_path.unlink(missing_ok=True)

    return {"status": "deleted", "document_id": document_id, "chunks_removed": deleted_chunks}

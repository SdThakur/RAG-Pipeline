"""
Document management endpoints: upload (ingest), list, and delete.

Uploads are accepted asynchronously — the file is saved and validated
synchronously, then the parse/chunk/embed/index pipeline runs in the
background via FastAPI's ``BackgroundTasks``.  Callers receive an
immediate ``202 Accepted`` and can poll ``GET /documents/{id}/status``
to track progress.

Supports multi-format ingestion: PDF, DOCX, TXT, MD, CSV, JSON, LOG, etc.
"""

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status

from app.config import settings
from app.models import (
    DocumentInfo,
    DocumentSummary,
    IngestionTask,
    UploadAcceptedResponse,
)
from app.rag.parsers import SUPPORTED_EXTENSIONS
from app.rag.pipeline import IngestionError, ingest_document, remove_document
from app.rag.vectorstore import get_collection, list_document_ids
from app.tasks import task_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


# ------------------------------------------------------------------
# Background worker
# ------------------------------------------------------------------

def _run_ingestion(dest_path: Path, filename: str, document_id: str) -> None:
    """Execute the full ingestion pipeline in a background thread.

    Updates the task manager with progress and final status.
    """
    task_manager.update_status(document_id, "processing")
    try:
        result = ingest_document(dest_path, original_filename=filename, document_id=document_id)
        task_manager.update_status(
            document_id,
            "completed",
            result={
                "document_id": document_id,
                "filename": filename,
                "page_count": result["page_count"],
                "chunk_count": result["chunk_count"],
            },
        )
    except IngestionError as exc:
        dest_path.unlink(missing_ok=True)
        logger.error("Ingestion failed for %s: %s", filename, exc)
        task_manager.update_status(document_id, "failed", error=str(exc))
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.exception("Unexpected error ingesting %s", filename)
        task_manager.update_status(document_id, "failed", error="Failed to process document")


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@router.post("/upload", response_model=UploadAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {supported}",
        )

    document_id = str(uuid.uuid4())
    dest_path: Path = settings.upload_dir / f"{document_id}{ext}"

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

    task_manager.create_task(document_id, filename)
    background_tasks.add_task(_run_ingestion, dest_path, filename, document_id)

    return UploadAcceptedResponse(
        status="accepted",
        document_id=document_id,
        message="Document upload accepted. Poll GET /documents/{document_id}/status for progress.",
    )


@router.get("/{document_id}/status", response_model=IngestionTask)
async def get_document_status(document_id: str):
    """Return the current ingestion status for a document."""
    task = task_manager.get_task(document_id)
    if task is None:
        raise HTTPException(status_code=404, detail="No ingestion task found for this document")
    return IngestionTask(**task)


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

    # Remove stored files matching this document ID (best-effort).
    for file_path in settings.upload_dir.glob(f"{document_id}.*"):
        file_path.unlink(missing_ok=True)

    return {"status": "deleted", "document_id": document_id, "chunks_removed": deleted_chunks}

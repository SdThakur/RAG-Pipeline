"""
Persistent local vector store used by the RAG MVP.

This keeps the same public surface as the previous Chroma-backed version,
but stores chunks in a JSON file and performs cosine similarity search in
pure Python so the project installs cleanly on Windows and Python 3.13.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.rag.chunking import Chunk
from app.rag.embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)

_collection = None


def _store_path() -> Path:
    return settings.chroma_dir / f"{settings.collection_name}.json"


def _normalize_vector(values: list[float]) -> list[float]:
    vector = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector.tolist()


class LocalVectorCollection:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.path.exists():
                self._records = {}
                return

            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Failed to load vector store from %s; starting empty", self.path, exc_info=True)
                self._records = {}
                return

            records: dict[str, dict[str, Any]] = {}
            for item in payload.get("records", []):
                record_id = item.get("id")
                if not record_id:
                    continue
                records[str(record_id)] = {
                    "id": str(record_id),
                    "document": item.get("document", ""),
                    "metadata": item.get("metadata", {}),
                    "embedding": item.get("embedding", []),
                }
            self._records = records

    def _save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"records": list(self._records.values())}
            self.path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    def add(self, ids: list[str], embeddings: list[list[float]], documents: list[str], metadatas: list[dict[str, Any]]):
        with self._lock:
            for record_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
                self._records[str(record_id)] = {
                    "id": str(record_id),
                    "document": document,
                    "metadata": metadata,
                    "embedding": _normalize_vector(embedding),
                }
            self._save()

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def get(self, where: dict[str, Any] | None = None, include: list[str] | None = None):
        include = include or []
        with self._lock:
            items = self._filtered_records(where)
            result: dict[str, Any] = {"ids": [item["id"] for item in items]}
            if "documents" in include:
                result["documents"] = [item["document"] for item in items]
            if "metadatas" in include or not include:
                result["metadatas"] = [item["metadata"] for item in items]
            if "embeddings" in include:
                result["embeddings"] = [item["embedding"] for item in items]
            return result

    def delete(self, ids: list[str] | None = None):
        if not ids:
            return
        with self._lock:
            for record_id in ids:
                self._records.pop(str(record_id), None)
            self._save()

    def query(self, query_embeddings: list[list[float]], n_results: int, where: dict[str, Any] | None = None, include: list[str] | None = None):
        include = include or []
        with self._lock:
            candidates = self._filtered_records(where)
            if not candidates:
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

            query_vector = np.asarray(query_embeddings[0], dtype=np.float64)
            query_norm = np.linalg.norm(query_vector)
            if query_norm > 0:
                query_vector = query_vector / query_norm

            scored: list[tuple[float, dict[str, Any]]] = []
            for item in candidates:
                embedding = np.asarray(item["embedding"], dtype=np.float64)
                score = float(np.dot(query_vector, embedding))
                scored.append((score, item))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            selected = scored[:n_results]

            docs = [item["document"] for _, item in selected] if "documents" in include else []
            metas = [item["metadata"] for _, item in selected] if "metadatas" in include else []
            distances = [1.0 - score for score, _ in selected] if "distances" in include else []
            ids = [item["id"] for _, item in selected]
            return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [distances]}

    def _filtered_records(self, where: dict[str, Any] | None):
        records = list(self._records.values())
        if not where:
            return records

        document_filter = where.get("document_id")
        if isinstance(document_filter, dict) and "$in" in document_filter:
            allowed = set(document_filter.get("$in", []))
            return [item for item in records if item.get("metadata", {}).get("document_id") in allowed]

        if isinstance(document_filter, str):
            return [item for item in records if item.get("metadata", {}).get("document_id") == document_filter]

        return records


def get_client():
    return get_collection()


def get_collection():
    """Return (creating if needed) the main document chunk collection."""
    global _collection
    if _collection is None:
        _collection = LocalVectorCollection(_store_path())
    return _collection


def add_chunks(chunks: list[Chunk]) -> int:
    """Embed and store a batch of chunks. Returns the number of chunks stored."""
    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    ids = [
        f"{c.metadata['document_id']}__p{c.metadata.get('page', 0)}__c{c.metadata['chunk_index']}"
        for c in chunks
    ]
    metadatas = [c.metadata for c in chunks]

    collection = get_collection()
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    logger.info("Stored %d chunks in collection '%s'", len(chunks), settings.collection_name)
    return len(chunks)


def query(
    query_text: str,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """
    Run a semantic search against the collection.

    Returns a list of dicts: {text, metadata, score} sorted by descending
    similarity (score is cosine similarity in [-1, 1], higher = more similar).

    If `document_ids` is provided, results are restricted to those documents
    (per-document / per-collection filtering).
    If `score_threshold` is provided (or configured globally), results below
    that similarity score are dropped.
    """
    top_k = top_k or settings.top_k
    threshold = settings.similarity_threshold if score_threshold is None else score_threshold

    collection = get_collection()
    if collection.count() == 0:
        return []

    where = {"document_id": {"$in": document_ids}} if document_ids else None

    query_embedding = embed_query(query_text)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, max(collection.count(), 1)),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for text, meta, dist in zip(docs, metas, dists):
        score = 1.0 - dist
        if score < threshold:
            continue
        hits.append({"text": text, "metadata": meta, "score": score})

    return hits


def delete_document(document_id: str) -> int:
    """Delete all chunks belonging to a document. Returns the number of chunks deleted."""
    collection = get_collection()
    existing = collection.get(where={"document_id": document_id}, include=[])
    ids = existing.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    logger.info("Deleted %d chunks for document '%s'", len(ids), document_id)
    return len(ids)


def list_document_ids() -> list[str]:
    """Return the distinct document_ids currently indexed."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    all_meta = collection.get(include=["metadatas"])
    doc_ids = {m["document_id"] for m in all_meta.get("metadatas", []) if m and "document_id" in m}
    return sorted(doc_ids)


def collection_stats() -> dict[str, Any]:
    collection = get_collection()
    return {
        "collection_name": settings.collection_name,
        "total_chunks": collection.count(),
        "documents_indexed": len(list_document_ids()),
    }

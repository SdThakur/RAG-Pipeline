"""
Persistent local vector store used by the RAG MVP.

This keeps the same public surface as the previous Chroma-backed version,
but stores chunks in a SQLite database and performs cosine similarity search
via batch NumPy (matrix multiplication) so the project installs cleanly on
Windows and Python 3.13.

Supports hybrid search (dense embeddings + BM25 keyword search combined via
Reciprocal Rank Fusion).
"""

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.rag.bm25 import BM25Index, reciprocal_rank_fusion
from app.rag.chunking import Chunk
from app.rag.embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)

_collection = None


def _store_path() -> Path:
    return settings.chroma_dir / f"{settings.collection_name}.db"


def _legacy_json_path() -> Path:
    return settings.chroma_dir / f"{settings.collection_name}.json"


def _normalize_vector(values: list[float]) -> list[float]:
    vector = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector.tolist()


class SQLiteVectorStore:
    """SQLite-backed vector store with batch NumPy cosine-similarity search."""

    _CREATE_TABLE = """
        CREATE TABLE IF NOT EXISTS chunks (
            id        TEXT PRIMARY KEY,
            document  TEXT NOT NULL,
            metadata  TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._bm25_cache: tuple[frozenset[str], BM25Index] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(self._CREATE_TABLE)
        self._conn.commit()
        self._maybe_migrate_json()

    # ------------------------------------------------------------------
    # Migration from legacy JSON store
    # ------------------------------------------------------------------
    def _maybe_migrate_json(self) -> None:
        json_path = _legacy_json_path()
        if not json_path.exists():
            return
        if self.count() > 0:
            return

        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning(
                "Failed to read legacy JSON store at %s; skipping migration",
                json_path,
                exc_info=True,
            )
            return

        records = payload.get("records", [])
        if not records:
            return

        logger.info("Migrating %d records from JSON store to SQLite …", len(records))
        with self._lock:
            cur = self._conn.cursor()
            for item in records:
                record_id = item.get("id")
                if not record_id:
                    continue
                embedding = _normalize_vector(item.get("embedding", []))
                emb_blob = np.asarray(embedding, dtype=np.float64).tobytes()
                meta_json = json.dumps(item.get("metadata", {}), ensure_ascii=True)
                cur.execute(
                    "INSERT OR IGNORE INTO chunks (id, document, metadata, embedding) VALUES (?, ?, ?, ?)",
                    (str(record_id), item.get("document", ""), meta_json, emb_blob),
                )
            self._conn.commit()
        logger.info("Migration complete — %d chunks now in SQLite", self.count())

    # ------------------------------------------------------------------
    # Public interface (same signatures as LocalVectorCollection)
    # ------------------------------------------------------------------
    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            for record_id, embedding, document, metadata in zip(
                ids, embeddings, documents, metadatas
            ):
                norm_emb = _normalize_vector(embedding)
                emb_blob = np.asarray(norm_emb, dtype=np.float64).tobytes()
                meta_json = json.dumps(metadata, ensure_ascii=True)
                cur.execute(
                    "INSERT OR REPLACE INTO chunks (id, document, metadata, embedding) VALUES (?, ?, ?, ?)",
                    (str(record_id), document, meta_json, emb_blob),
                )
            self._conn.commit()
            self._bm25_cache = None

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return row[0] if row else 0

    def get(
        self,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        include = include or []
        with self._lock:
            rows = self._select_rows(where)
            result: dict[str, Any] = {"ids": [r[0] for r in rows]}
            if "documents" in include:
                result["documents"] = [r[1] for r in rows]
            if "metadatas" in include or not include:
                result["metadatas"] = [json.loads(r[2]) for r in rows]
            if "embeddings" in include:
                result["embeddings"] = [
                    np.frombuffer(r[3], dtype=np.float64).tolist() for r in rows
                ]
            return result

    def delete(self, ids: list[str] | None = None) -> None:
        if not ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"DELETE FROM chunks WHERE id IN ({placeholders})",
                [str(i) for i in ids],
            )
            self._conn.commit()
            self._bm25_cache = None

    def bm25_index(self, texts_by_id: dict[str, str]) -> BM25Index:
        """Return a BM25 index over these chunks, reusing the last one if the IDs match."""
        key = frozenset(texts_by_id)
        with self._lock:
            if self._bm25_cache is None or self._bm25_cache[0] != key:
                index = BM25Index()
                index.index(list(texts_by_id), list(texts_by_id.values()))
                self._bm25_cache = (key, index)
            return self._bm25_cache[1]

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        include = include or []
        with self._lock:
            rows = self._select_rows(where)
            if not rows:
                return {
                    "ids": [[]],
                    "documents": [[]],
                    "metadatas": [[]],
                    "distances": [[]],
                }

            query_vector = np.asarray(query_embeddings[0], dtype=np.float64)
            query_norm = np.linalg.norm(query_vector)
            if query_norm > 0:
                query_vector = query_vector / query_norm

            dim = query_vector.shape[0]
            n = len(rows)
            emb_matrix = np.empty((n, dim), dtype=np.float64)
            for i, row in enumerate(rows):
                emb_matrix[i] = np.frombuffer(row[3], dtype=np.float64)

            scores = emb_matrix @ query_vector  # batch cosine similarity

            if n_results < n:
                top_indices = np.argpartition(scores, -n_results)[-n_results:]
                top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
            else:
                top_indices = np.argsort(scores)[::-1]

            sel_rows = [rows[i] for i in top_indices]
            sel_scores = scores[top_indices]

            ids = [r[0] for r in sel_rows]
            docs = (
                [r[1] for r in sel_rows] if "documents" in include else []
            )
            metas = (
                [json.loads(r[2]) for r in sel_rows] if "metadatas" in include else []
            )
            distances = (
                [float(1.0 - s) for s in sel_scores]
                if "distances" in include
                else []
            )

            return {
                "ids": [ids],
                "documents": [docs],
                "metadatas": [metas],
                "distances": [distances],
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _select_rows(
        self, where: dict[str, Any] | None
    ) -> list[tuple[str, str, str, bytes]]:
        """Return rows as (id, document, metadata_json, embedding_blob).

        Applies document_id filtering when *where* contains a
        ``document_id`` key (either a plain string or ``{"$in": [...]}``)
        by extracting the value from the JSON *metadata* column.
        """
        base = "SELECT id, document, metadata, embedding FROM chunks"
        params: list[Any] = []

        if where:
            document_filter = where.get("document_id")
            if isinstance(document_filter, dict) and "$in" in document_filter:
                allowed = document_filter["$in"]
                placeholders = ",".join("?" for _ in allowed)
                base += (
                    f" WHERE json_extract(metadata, '$.document_id') IN ({placeholders})"
                )
                params.extend(allowed)
            elif isinstance(document_filter, str):
                base += " WHERE json_extract(metadata, '$.document_id') = ?"
                params.append(document_filter)

        return self._conn.execute(base, params).fetchall()


def get_client():
    return get_collection()


def get_collection():
    """Return (creating if needed) the main document chunk collection."""
    global _collection
    if _collection is None:
        _collection = SQLiteVectorStore(_store_path())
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
    hybrid: bool | None = None,
) -> list[dict[str, Any]]:
    """
    Run a search against the collection.

    Supports both dense semantic search and hybrid search (combining dense vector
    search and BM25 sparse keyword search via Reciprocal Rank Fusion). In hybrid
    mode each method ranks every chunk in scope and contributes its own top
    candidates, so a keyword match is found even if dense search ranks it low.

    Returns a list of dicts: {text, metadata, score} sorted by descending
    relevance score.
    """
    top_k = top_k or settings.top_k
    threshold = settings.similarity_threshold if score_threshold is None else score_threshold
    use_hybrid = settings.enable_hybrid_search if hybrid is None else hybrid

    collection = get_collection()
    if collection.count() == 0:
        return []

    where = {"document_id": {"$in": document_ids}} if document_ids else None

    # Step 1: Dense vector retrieval
    candidate_k = top_k * 3
    query_embedding = embed_query(query_text)
    results = collection.query(
        query_embeddings=[query_embedding],
        # BM25 needs every chunk in scope, not just the dense candidates.
        n_results=collection.count() if use_hybrid else min(top_k, collection.count()),
        where=where,
        include=["ids", "documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    eligible: list[dict[str, Any]] = []  # sorted by descending cosine similarity

    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        score = 1.0 - dist
        if score < threshold:
            continue
        eligible.append({"id": cid, "text": text, "metadata": meta, "score": score})

    vector_hits = eligible[:candidate_k]

    if not use_hybrid or not vector_hits:
        return [{"text": h["text"], "metadata": h["metadata"], "score": h["score"]} for h in vector_hits[:top_k]]

    # Step 2: BM25 keyword retrieval over all chunks in scope. The index covers
    # chunks below the similarity floor too, so that it can be reused between
    # queries; those chunks are dropped from the ranking.
    eligible_by_id = {h["id"]: h for h in eligible}
    bm25 = collection.bm25_index(dict(zip(ids, docs)))
    bm25_ranked = [pair for pair in bm25.score(query_text) if pair[1] in eligible_by_id][:candidate_k]

    # If BM25 found keyword matches, fuse rankings via Reciprocal Rank Fusion
    if bm25_ranked:
        fused = reciprocal_rank_fusion(
            vector_results=vector_hits,
            bm25_results=bm25_ranked,
            all_chunks_by_id=eligible_by_id,
            top_k=top_k,
        )
        return [{"text": f["text"], "metadata": f["metadata"], "score": f["score"]} for f in fused]

    # If no keyword matches, preserve dense vector results
    return [{"text": h["text"], "metadata": h["metadata"], "score": h["score"]} for h in vector_hits[:top_k]]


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

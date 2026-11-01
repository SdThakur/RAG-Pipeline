"""
BM25 (Best Matching 25) implementation for keyword retrieval.

Provides sparse keyword-based retrieval without external dependencies,
designed to be combined with dense vector search via Reciprocal Rank Fusion (RRF).
"""

import math
import re
from collections import Counter
from typing import Any


def tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer with lowercasing."""
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """
    In-memory BM25 index built from a collection of text chunks.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lens: list[int] = []
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_ids: list[str] = []
        self.idf: dict[str, float] = {}

    def index(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Build the index from chunk IDs and their text contents."""
        self.doc_ids = list(chunk_ids)
        self.corpus_size = len(texts)
        if self.corpus_size == 0:
            self.avg_doc_len = 0.0
            self.doc_lens = []
            self.doc_term_freqs = []
            self.idf = {}
            return

        self.doc_lens = []
        self.doc_term_freqs = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = tokenize(text)
            self.doc_lens.append(len(tokens))
            term_freq = Counter(tokens)
            self.doc_term_freqs.append(term_freq)
            for term in term_freq.keys():
                df[term] += 1

        self.avg_doc_len = sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 0.0

        # Calculate IDF: log((N - df + 0.5) / (df + 0.5) + 1.0)
        self.idf = {}
        for term, freq in df.items():
            self.idf[term] = math.log(((self.corpus_size - freq + 0.5) / (freq + 0.5)) + 1.0)

    def score(self, query: str) -> list[tuple[float, str]]:
        """
        Score all indexed documents against query.
        Returns list of (bm25_score, chunk_id) sorted descending by score.
        """
        if self.corpus_size == 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores: list[float] = [0.0] * self.corpus_size

        for token in query_tokens:
            idf_val = self.idf.get(token)
            if not idf_val:
                continue

            for idx in range(self.corpus_size):
                tf = self.doc_term_freqs[idx].get(token, 0)
                if tf == 0:
                    continue

                doc_len = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                numer = tf * (self.k1 + 1.0)
                scores[idx] += idf_val * (numer / denom)

        ranked = [(scores[idx], self.doc_ids[idx]) for idx in range(self.corpus_size) if scores[idx] > 0]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return ranked


def reciprocal_rank_fusion(
    vector_results: list[dict[str, Any]],
    bm25_results: list[tuple[float, str]],
    all_chunks_by_id: dict[str, dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """
    Combine vector results and BM25 results using Reciprocal Rank Fusion (RRF).

    RRF score = sum( 1 / (k + rank_i) ) across retrieval methods.
    """
    scores: dict[str, float] = {}

    # Rank vector results (rank starting from 1)
    for rank, item in enumerate(vector_results, start=1):
        chunk_id = item["id"]
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    # Rank BM25 results
    for rank, (_bm25_score, chunk_id) in enumerate(bm25_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    # Sort candidates by combined RRF score
    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

    merged_results: list[dict[str, Any]] = []
    for cid in sorted_ids:
        chunk_data = all_chunks_by_id.get(cid)
        if chunk_data:
            merged_results.append({
                "id": cid,
                "text": chunk_data["text"],
                "metadata": chunk_data["metadata"],
                "score": round(scores[cid], 5),
            })

    return merged_results


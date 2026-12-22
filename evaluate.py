"""Compare dense and hybrid retrieval on the SciFact dev claims.

Get the data:
    curl -LO https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
    tar -xzf data.tar.gz
Run:
    python evaluate.py data

The index is built in a temporary directory, so your own documents are not
touched. Chunking and the embedding model follow your settings (`.env`).
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from app.config import settings
from app.rag import vectorstore
from app.rag.chunking import chunk_page_text
from app.rag.embeddings import is_using_fallback_embedder


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ranked_documents(claim: str, top_k: int, hybrid: bool) -> list[str]:
    """Document ids in order of each document's best-ranked chunk."""
    hits = vectorstore.query(claim, top_k=top_k, hybrid=hybrid)
    return list(dict.fromkeys(h["metadata"]["document_id"] for h in hits))


def main(data_dir: Path) -> None:
    if is_using_fallback_embedder():
        raise SystemExit("The embedding model did not load, so the scores would be meaningless.")

    corpus = load(data_dir / "corpus.jsonl")
    # Only claims with at least one labelled evidence abstract can be scored.
    claims = [c for c in load(data_dir / "claims_dev.jsonl") if c["evidence"]]

    chunks = []
    for doc in corpus:
        chunks += chunk_page_text(
            f"{doc['title']} {' '.join(doc['abstract'])}",
            settings.chunk_size,
            settings.chunk_overlap,
            {"document_id": str(doc["doc_id"]), "page": 1},
        )
    vectorstore.add_chunks(chunks)
    print(f"{len(corpus)} documents, {len(chunks)} chunks, {len(claims)} claims")

    for name, hybrid in (("Dense", False), ("Hybrid", True)):
        start = time.perf_counter()
        top4 = [ranked_documents(c["claim"], 4, hybrid) for c in claims]
        ms = (time.perf_counter() - start) / len(claims) * 1000
        hit = sum(bool(set(c["evidence"]) & set(docs)) for c, docs in zip(claims, top4)) / len(claims)

        # A larger top_k, so that there are 10 distinct documents to rank.
        mrr = 0.0
        for c in claims:
            docs = ranked_documents(c["claim"], 30, hybrid)[:10]
            mrr += next((1 / i for i, d in enumerate(docs, 1) if d in c["evidence"]), 0)

        print(f"{name:7} hit@4 {hit:.3f}  MRR@10 {mrr / len(claims):.3f}  {ms:.0f} ms/query")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval on SciFact.")
    parser.add_argument("data_dir", nargs="?", default="data", type=Path, help="folder with corpus.jsonl")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings.chroma_dir = Path(tmp)
        main(args.data_dir)

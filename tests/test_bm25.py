"""
Tests for BM25 keyword search and Reciprocal Rank Fusion (RRF).
"""

from app.rag.bm25 import BM25Index, reciprocal_rank_fusion, tokenize


def test_tokenize():
    tokens = tokenize("Hello, World! This is a test 123.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "123" in tokens
    assert "," not in tokens


def test_bm25_scoring_exact_match():
    index = BM25Index()
    docs = [
        "Python is a popular programming language.",
        "Deep learning and neural networks with PyTorch.",
        "The quick brown fox jumps over the lazy dog.",
    ]
    ids = ["doc1", "doc2", "doc3"]
    index.index(ids, docs)

    scores = index.score("Python programming")
    assert len(scores) >= 1
    # Top scored document must be doc1
    assert scores[0][1] == "doc1"
    assert scores[0][0] > 0.0


def test_bm25_empty_index_and_query():
    index = BM25Index()
    assert index.score("anything") == []

    index.index(["doc1"], ["some text"])
    assert index.score("") == []
    assert index.score("   ") == []


def test_reciprocal_rank_fusion():
    vector_results = [
        {"id": "doc1", "text": "Python code", "metadata": {}, "score": 0.9},
        {"id": "doc2", "text": "Java code", "metadata": {}, "score": 0.8},
    ]
    bm25_results = [
        (2.5, "doc2"),
        (1.2, "doc1"),
    ]
    all_chunks = {
        "doc1": {"text": "Python code", "metadata": {"title": "Python"}},
        "doc2": {"text": "Java code", "metadata": {"title": "Java"}},
    }

    fused = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        all_chunks_by_id=all_chunks,
        rrf_k=60,
        top_k=2,
    )

    assert len(fused) == 2
    # Both documents should have fused scores
    assert fused[0]["score"] > 0
    assert fused[1]["score"] > 0
    assert "metadata" in fused[0]


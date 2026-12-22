from app.rag.chunking import Chunk
from app.rag import vectorstore


def test_add_and_query_returns_relevant_chunk(isolated_settings):
    chunks = [
        Chunk("The capital of France is Paris.", {"document_id": "doc1", "page": 1, "chunk_index": 0, "source_file": "a.pdf"}),
        Chunk("Bananas are a good source of potassium.", {"document_id": "doc2", "page": 1, "chunk_index": 0, "source_file": "b.pdf"}),
    ]
    assert vectorstore.add_chunks(chunks) == 2

    hits = vectorstore.query("What is the capital of France?", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["metadata"]["document_id"] == "doc1"


def test_query_can_be_scoped_to_document_ids(isolated_settings):
    chunks = [
        Chunk("Paris is in France.", {"document_id": "doc1", "page": 1, "chunk_index": 0, "source_file": "a.pdf"}),
        Chunk("Tokyo is in Japan.", {"document_id": "doc2", "page": 1, "chunk_index": 0, "source_file": "b.pdf"}),
    ]
    vectorstore.add_chunks(chunks)

    hits = vectorstore.query("capital city", top_k=5, document_ids=["doc2"])
    assert all(h["metadata"]["document_id"] == "doc2" for h in hits)


def test_delete_document_removes_only_its_chunks(isolated_settings):
    chunks = [
        Chunk("Chunk from doc1.", {"document_id": "doc1", "page": 1, "chunk_index": 0, "source_file": "a.pdf"}),
        Chunk("Chunk from doc2.", {"document_id": "doc2", "page": 1, "chunk_index": 0, "source_file": "b.pdf"}),
    ]
    vectorstore.add_chunks(chunks)

    removed = vectorstore.delete_document("doc1")
    assert removed == 1
    assert vectorstore.list_document_ids() == ["doc2"]


def test_collection_stats(isolated_settings):
    chunks = [
        Chunk("text one", {"document_id": "doc1", "page": 1, "chunk_index": 0, "source_file": "a.pdf"}),
        Chunk("text two", {"document_id": "doc1", "page": 2, "chunk_index": 0, "source_file": "a.pdf"}),
    ]
    vectorstore.add_chunks(chunks)

    stats = vectorstore.collection_stats()
    assert stats["total_chunks"] == 2
    assert stats["documents_indexed"] == 1


def test_query_on_empty_collection_returns_empty(isolated_settings):
    assert vectorstore.query("anything") == []


def test_hybrid_query_finds_keyword_match_outside_dense_candidates(isolated_settings, monkeypatch):
    # Fake embeddings so that dense search ranks the only keyword match last.
    def fake_embed(texts):
        return [[0.1, 1.0] if "ERR_0x89" in text else [1.0, 0.0] for text in texts]

    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed)
    monkeypatch.setattr(vectorstore, "embed_query", lambda text: [1.0, 0.0])

    texts = [f"General note number {i}." for i in range(20)] + ["ERR_0x89 means the token expired."]
    vectorstore.add_chunks(
        [Chunk(text, {"document_id": f"doc{i}", "page": 1, "chunk_index": 0}) for i, text in enumerate(texts)]
    )

    def found(**kwargs):
        return [h["metadata"]["document_id"] for h in vectorstore.query("ERR_0x89", top_k=2, **kwargs)]

    assert "doc20" in found(hybrid=True)
    assert "doc20" not in found(hybrid=False)
    # The document filter and the similarity floor still apply to keyword matches.
    assert "doc20" not in found(hybrid=True, document_ids=["doc0", "doc1"])
    assert "doc20" not in found(hybrid=True, score_threshold=0.5)


def test_hybrid_query_sees_chunks_replaced_or_deleted_after_earlier_query(isolated_settings):
    meta = {"document_id": "doc1", "page": 1, "chunk_index": 0}
    vectorstore.add_chunks([Chunk("alpha release notes", meta)])
    assert vectorstore.query("alpha", hybrid=True)[0]["text"] == "alpha release notes"
    index = vectorstore.get_collection()._bm25_cache[1]

    # A different query with a different similarity floor still reuses the index.
    vectorstore.query("release", hybrid=True, score_threshold=-1.0)
    assert vectorstore.get_collection()._bm25_cache[1] is index  # reused

    # Same chunk ID with new text must not be served from the old index.
    vectorstore.add_chunks([Chunk("beta release notes", meta)])
    vectorstore.query("beta", hybrid=True)
    rebuilt = vectorstore.get_collection()._bm25_cache[1]
    assert rebuilt is not index and "beta" in rebuilt.idf and "alpha" not in rebuilt.idf

    vectorstore.delete_document("doc1")
    assert vectorstore.query("beta", hybrid=True) == []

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

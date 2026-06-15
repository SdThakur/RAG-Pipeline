from app.rag.chunking import chunk_page_text


def test_short_text_returns_single_chunk():
    chunks = chunk_page_text("hello world", chunk_size=100, chunk_overlap=10, base_metadata={"document_id": "d1"})
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].metadata == {"document_id": "d1", "chunk_index": 0}


def test_long_text_is_split_into_multiple_chunks():
    text = "Sentence one. " * 100  # ~1400 chars
    chunks = chunk_page_text(text, chunk_size=200, chunk_overlap=20, base_metadata={"document_id": "d1"})
    assert len(chunks) > 1
    for c in chunks:
        # allow some slack for overlap
        assert len(c.text) <= 200 + 20 + 1


def test_chunk_indices_are_sequential():
    text = "word " * 500
    chunks = chunk_page_text(text, chunk_size=100, chunk_overlap=10, base_metadata={"document_id": "d1"})
    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


def test_overlap_carries_text_between_chunks():
    text = ("AAAA. " * 20) + ("BBBB. " * 20)
    chunks = chunk_page_text(text, chunk_size=60, chunk_overlap=15, base_metadata={"document_id": "d1"})
    # The second chunk should contain a tail fragment from the first chunk.
    assert len(chunks) >= 2
    first_tail = chunks[0].text[-15:]
    assert any(first_tail[:5] in c.text for c in chunks[1:])


def test_empty_text_returns_no_chunks():
    chunks = chunk_page_text("   ", chunk_size=100, chunk_overlap=10, base_metadata={"document_id": "d1"})
    assert chunks == []


def test_base_metadata_is_preserved_and_not_mutated():
    base = {"document_id": "d1", "page": 3, "source_file": "x.pdf"}
    chunks = chunk_page_text("short text", chunk_size=100, chunk_overlap=10, base_metadata=base)
    assert chunks[0].metadata["document_id"] == "d1"
    assert chunks[0].metadata["page"] == 3
    assert chunks[0].metadata["source_file"] == "x.pdf"
    # original dict should not have been mutated with chunk_index
    assert "chunk_index" not in base

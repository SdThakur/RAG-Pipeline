def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_stats_empty(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_chunks"] == 0
    assert data["documents_indexed"] == 0


def test_upload_rejects_unsupported_format(client):
    resp = client.post(
        "/documents/upload",
        files={"file": ("program.exe", b"\x00\x01test", "application/octet-stream")},
    )
    assert resp.status_code == 400


def test_upload_text_file_accepted(client):
    resp = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"This is a supported text document.", "text/plain")},
    )
    assert resp.status_code == 202
    assert resp.json()["status"] == "accepted"


def test_upload_list_search_chat_delete_flow(client, sample_pdf_bytes):
    # Upload (async returns 202)
    resp = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 202
    upload_data = resp.json()
    document_id = upload_data["document_id"]
    assert upload_data["status"] == "accepted"

    # Status check
    status_resp = client.get(f"/documents/{document_id}/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "completed"
    assert status_data["result"]["page_count"] == 2
    assert status_data["result"]["chunk_count"] >= 1
    chunk_count = status_data["result"]["chunk_count"]

    # List
    resp = client.get("/documents")
    assert resp.status_code == 200
    docs = resp.json()
    assert any(d["document_id"] == document_id for d in docs)

    # Search
    resp = client.post("/search", json={"query": "per-diem Dubai"})
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) >= 1
    assert results[0]["source_file"] == "policy.pdf"

    # Chat (no LLM configured -> extractive fallback, still 200)
    resp = client.post("/chat", json={"question": "What is the meal allowance?", "document_ids": [document_id]})
    assert resp.status_code == 200
    chat_data = resp.json()
    assert chat_data["retrieved_chunks"] >= 1
    assert chat_data["used_llm"] is False
    assert len(chat_data["sources"]) >= 1

    # Delete
    resp = client.delete(f"/documents/{document_id}")
    assert resp.status_code == 200
    assert resp.json()["chunks_removed"] == chunk_count

    # Confirm gone
    resp = client.get("/documents")
    assert resp.json() == []


def test_delete_nonexistent_document_returns_404(client):
    resp = client.delete("/documents/does-not-exist")
    assert resp.status_code == 404


def test_chat_with_no_documents_indexed(client):
    resp = client.post("/chat", json={"question": "anything?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["retrieved_chunks"] == 0
    assert data["sources"] == []

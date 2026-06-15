from pathlib import Path

import pytest

from app.rag.pipeline import IngestionError, ask, ingest_pdf, remove_document
from app.rag import vectorstore


def test_ingest_pdf_and_ask(isolated_settings, sample_pdf_bytes, tmp_path):
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(sample_pdf_bytes)

    result = ingest_pdf(pdf_path, original_filename="policy.pdf")
    assert result["page_count"] == 2
    assert result["chunk_count"] >= 1
    assert result["filename"] == "policy.pdf"

    answer = ask("How many days in advance must international flights be booked?", document_ids=[result["document_id"]])
    assert answer["retrieved_chunks"] >= 1
    assert answer["sources"]
    # Without GEMINI_API_KEY, falls back to extractive answer.
    assert answer["used_llm"] is False
    assert "14 days" in answer["answer"] or "book flights" in answer["answer"]


def test_ingest_then_remove_document(isolated_settings, sample_pdf_bytes, tmp_path):
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(sample_pdf_bytes)

    result = ingest_pdf(pdf_path, original_filename="policy.pdf")
    assert vectorstore.list_document_ids() == [result["document_id"]]

    removed = remove_document(result["document_id"])
    assert removed == result["chunk_count"]
    assert vectorstore.list_document_ids() == []


def test_ingest_invalid_pdf_raises(isolated_settings, tmp_path):
    bad_path = tmp_path / "not_a_pdf.pdf"
    bad_path.write_bytes(b"this is not a pdf")

    with pytest.raises(IngestionError):
        ingest_pdf(bad_path, original_filename="not_a_pdf.pdf")


def test_ask_with_no_documents_returns_no_context_message(isolated_settings):
    answer = ask("What is in the documents?")
    assert answer["retrieved_chunks"] == 0
    assert "couldn't find" in answer["answer"].lower() or "don't have" in answer["answer"].lower()

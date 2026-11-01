"""
Shared pytest fixtures.

Each test gets an isolated vector-store persistence directory and upload
directory so tests don't interfere with each other or with real data.
"""

import importlib

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


@pytest.fixture()
def isolated_settings(tmp_path, monkeypatch):
    """Point storage paths at a temp directory and reset cached singletons."""
    from app import config

    chroma_dir = tmp_path / "chroma_data"
    upload_dir = tmp_path / "uploaded_docs"
    chroma_dir.mkdir()
    upload_dir.mkdir()

    monkeypatch.setattr(config.settings, "chroma_dir", chroma_dir)
    monkeypatch.setattr(config.settings, "upload_dir", upload_dir)
    monkeypatch.setattr(config.settings, "gemini_api_key", None)

    # Reset cached vector store so the new paths take effect.
    from app.rag import vectorstore

    vectorstore._client = None
    vectorstore._collection = None

    yield config.settings

    vectorstore._client = None
    vectorstore._collection = None


@pytest.fixture()
def app_module(isolated_settings):
    """Import (or re-import) the FastAPI app after settings are isolated."""
    from app import main

    importlib.reload(main)
    return main


@pytest.fixture()
def client(app_module):
    return TestClient(app_module.app)


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    """Generate a small two-page PDF with known text content."""
    import io

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    c.drawString(72, 720, "Company Travel Policy")
    c.drawString(72, 700, "Employees traveling internationally must book flights at least")
    c.drawString(72, 685, "14 days in advance to qualify for reimbursement.")
    c.drawString(72, 660, "The maximum daily meal allowance for international travel is 75 dollars.")
    c.showPage()

    c.drawString(72, 720, "Reimbursement Process")
    c.drawString(72, 700, "All receipts must be submitted within 30 days of return.")
    c.drawString(72, 685, "Reimbursements are processed by the finance team within 10 business days.")
    c.drawString(72, 660, "Dubai is classified as a Tier 2 destination for per-diem purposes.")
    c.showPage()

    c.save()
    return buf.getvalue()


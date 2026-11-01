"""
Tests for multi-format document parsers (PDF, DOCX, TXT, Markdown).
"""

import io
import zipfile
import pytest

from app.rag.parsers import (
    DocumentParserError,
    get_parser,
    parse_document,
)
from app.rag.parsers.docx import parse_docx
from app.rag.parsers.text import parse_text


def _create_sample_docx_bytes(paragraphs: list[str]) -> bytes:
    """Helper to generate a minimal valid docx in memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        p_xml = ""
        for p in paragraphs:
            p_xml += f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"

        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f'<w:body>{p_xml}</w:body>'
            '</w:document>'
        )
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def test_parse_plain_text(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Introduction to RAG\n\nRetrieval Augmented Generation combines search and LLMs.", encoding="utf-8")

    doc = parse_text(txt_file, "notes.txt")
    assert doc.filename == "notes.txt"
    assert doc.page_count >= 1
    assert "Retrieval Augmented Generation" in doc.pages[0].text


def test_parse_markdown(tmp_path):
    md_file = tmp_path / "guide.md"
    md_file.write_text("# Title\n\nFirst paragraph.\n\nSecond paragraph.", encoding="utf-8")

    doc = parse_document(md_file, "guide.md")
    assert doc.filename == "guide.md"
    assert len(doc.pages) >= 1
    assert "First paragraph." in doc.pages[0].text


def test_parse_docx(tmp_path):
    docx_file = tmp_path / "sample.docx"
    docx_file.write_bytes(_create_sample_docx_bytes([
        "First paragraph of the Word document.",
        "Second paragraph with policy guidelines.",
    ]))

    doc = parse_docx(docx_file, "sample.docx")
    assert doc.filename == "sample.docx"
    assert len(doc.pages) >= 1
    full_text = " ".join(p.text for p in doc.pages)
    assert "First paragraph of the Word document." in full_text
    assert "policy guidelines" in full_text


def test_unsupported_format_raises(tmp_path):
    bad_file = tmp_path / "data.xyz"
    bad_file.write_text("test")

    with pytest.raises(DocumentParserError) as exc_info:
        get_parser("data.xyz")
    assert "Unsupported file format '.xyz'" in str(exc_info.value)


def test_empty_text_file_raises(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n   ", encoding="utf-8")

    with pytest.raises(DocumentParserError):
        parse_text(empty_file, "empty.txt")


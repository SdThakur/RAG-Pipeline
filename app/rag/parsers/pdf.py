"""
PDF document parser using pypdf.
"""

import logging
from pathlib import Path
from pypdf import PdfReader

from app.rag.parsers.base import DocumentParserError, ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)


def parse_pdf(file_path: Path, filename: str) -> ParsedDocument:
    """Extract pages and text from a PDF file."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise DocumentParserError(f"Failed to parse PDF: {exc}") from exc

    if len(reader.pages) == 0:
        raise DocumentParserError("PDF has no pages")

    pages: list[ParsedPage] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            logger.warning("Failed to extract text from page %d of %s", page_num, filename)
            text = ""

        if text.strip():
            pages.append(ParsedPage(page_number=page_num, text=text.strip()))

    if not pages:
        raise DocumentParserError("No extractable text found in PDF (it may be scanned/image-only)")

    return ParsedDocument(
        filename=filename,
        page_count=len(reader.pages),
        pages=pages,
    )


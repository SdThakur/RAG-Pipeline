"""
Unified document parser dispatcher supporting PDF, DOCX, TXT, MD, and more.
"""

from pathlib import Path
from typing import Callable

from app.rag.parsers.base import DocumentParserError, ParsedDocument, ParsedPage
from app.rag.parsers.docx import parse_docx
from app.rag.parsers.pdf import parse_pdf
from app.rag.parsers.text import parse_text

SUPPORTED_EXTENSIONS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_text,
    ".md": parse_text,
    ".markdown": parse_text,
    ".rst": parse_text,
    ".csv": parse_text,
    ".json": parse_text,
    ".log": parse_text,
}


def get_parser(filename: str) -> Callable[[Path, str], ParsedDocument]:
    """Return the appropriate parser function based on file extension."""
    ext = Path(filename).suffix.lower()
    parser = SUPPORTED_EXTENSIONS.get(ext)
    if not parser:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise DocumentParserError(f"Unsupported file format '{ext}'. Supported formats: {supported}")
    return parser


def parse_document(file_path: Path, filename: str) -> ParsedDocument:
    """Parse document at file_path according to its filename extension."""
    parser = get_parser(filename)
    return parser(file_path, filename)


__all__ = [
    "DocumentParserError",
    "ParsedDocument",
    "ParsedPage",
    "parse_document",
    "get_parser",
    "SUPPORTED_EXTENSIONS",
]


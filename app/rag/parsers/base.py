"""
Document parsers package for extracting text and page/section structure
from various document formats (PDF, TXT, Markdown, DOCX, etc.).
"""

from pathlib import Path
from typing import NamedTuple


class ParsedPage(NamedTuple):
    page_number: int
    text: str


class ParsedDocument(NamedTuple):
    filename: str
    page_count: int
    pages: list[ParsedPage]


class DocumentParserError(Exception):
    """Raised when parsing fails."""
    pass


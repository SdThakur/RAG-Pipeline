"""
Plain text and Markdown document parser.
"""

from pathlib import Path
from app.rag.parsers.base import DocumentParserError, ParsedDocument, ParsedPage


def parse_text(file_path: Path, filename: str) -> ParsedDocument:
    """Read plain text or Markdown file and create logical sections/pages."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            content = file_path.read_text(encoding="latin-1")
        except Exception as exc:
            raise DocumentParserError(f"Failed to decode text file: {exc}") from exc
    except Exception as exc:
        raise DocumentParserError(f"Failed to read text file: {exc}") from exc

    if not content.strip():
        raise DocumentParserError("Text file is empty")

    # If the text is long (> 3000 chars), split into logical sections or pages (~2000 chars each)
    chunk_size = 2000
    if len(content) <= chunk_size:
        pages = [ParsedPage(page_number=1, text=content.strip())]
    else:
        # Split on markdown headers or double newlines
        paragraphs = content.split("\n\n")
        pages = []
        cur_text = ""
        page_no = 1
        for p in paragraphs:
            if len(cur_text) + len(p) > chunk_size and cur_text.strip():
                pages.append(ParsedPage(page_number=page_no, text=cur_text.strip()))
                page_no += 1
                cur_text = p + "\n\n"
            else:
                cur_text += p + "\n\n"
        if cur_text.strip():
            pages.append(ParsedPage(page_number=page_no, text=cur_text.strip()))

    return ParsedDocument(
        filename=filename,
        page_count=len(pages),
        pages=pages,
    )


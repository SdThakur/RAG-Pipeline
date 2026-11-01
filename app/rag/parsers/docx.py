"""
Microsoft Word (.docx) document parser using standard library zipfile + xml.
"""

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from app.rag.parsers.base import DocumentParserError, ParsedDocument, ParsedPage

# Word XML namespaces
XML_NAMESPACES = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
}


def parse_docx(file_path: Path, filename: str) -> ParsedDocument:
    """Extract paragraphs and text from a .docx file."""
    try:
        with zipfile.ZipFile(str(file_path)) as docx_zip:
            if "word/document.xml" not in docx_zip.namelist():
                raise DocumentParserError("Invalid .docx file: word/document.xml not found")
            xml_content = docx_zip.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise DocumentParserError(f"Corrupted or invalid docx file: {exc}") from exc
    except Exception as exc:
        raise DocumentParserError(f"Failed to open docx archive: {exc}") from exc

    try:
        tree = ET.fromstring(xml_content)
    except Exception as exc:
        raise DocumentParserError(f"Failed to parse docx XML: {exc}") from exc

    paragraphs: list[str] = []
    # Find all paragraph tags <w:p>
    for p_elem in tree.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        texts = [
            t_elem.text
            for t_elem in p_elem.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
            if t_elem.text
        ]
        p_text = "".join(texts).strip()
        if p_text:
            paragraphs.append(p_text)

    if not paragraphs:
        raise DocumentParserError("No extractable text found in .docx file")

    # Group into logical sections/pages (~2000 chars per page)
    chunk_size = 2000
    pages: list[ParsedPage] = []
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


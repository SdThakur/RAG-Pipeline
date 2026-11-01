"""
Recursive and boundary-aware chunking for parsed document text.

Splits text into overlapping chunks, preferring to break on paragraph, sentence,
and clause boundaries before falling back to word and character splits. Each
chunk carries metadata (document id, page number, chunk index, etc.) so it
can be traced back to its source for citations.
"""

import re
from dataclasses import dataclass, field
from typing import Any


# Separators tried in order, from "softest" semantic breaks to "hardest" character splits.
_SEPARATORS = [
    "\n\n",
    "\r\n\r\n",
    "\n",
    "? ",
    "! ",
    ". ",
    "; ",
    ", ",
    " ",
    "",
]


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_text(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split `text` using the given separators until pieces fit chunk_size."""
    text_clean = text.strip()
    if len(text_clean) <= chunk_size:
        return [text_clean] if text_clean else []

    if not separators:
        # Hard fallback: chop at chunk_size boundaries.
        return [text_clean[i:i + chunk_size].strip() for i in range(0, len(text_clean), chunk_size) if text_clean[i:i + chunk_size].strip()]

    sep, *rest = separators
    if sep == "":
        return [text_clean[i:i + chunk_size].strip() for i in range(0, len(text_clean), chunk_size) if text_clean[i:i + chunk_size].strip()]

    parts = text_clean.split(sep)
    pieces: list[str] = []
    current = ""

    for part in parts:
        part_str = part.strip()
        if not part_str:
            continue

        candidate = (current + sep + part_str) if current else part_str
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(part_str) > chunk_size:
                # Part itself is too big, recurse with the next separator.
                pieces.extend(_split_text(part_str, chunk_size, rest))
                current = ""
            else:
                current = part_str

    if current:
        pieces.append(current)

    return [p for p in pieces if p.strip()]


def _add_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Prepend a tail-overlap from the previous chunk to each chunk (except the first)."""
    if chunk_overlap <= 0 or len(pieces) <= 1:
        return pieces

    overlapped = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        # Pick the tail from the previous piece
        tail = prev[-chunk_overlap:].strip()
        merged = (tail + " " + cur).strip()
        # Avoid runaway growth past chunk_size due to overlap.
        if len(merged) > chunk_size + chunk_overlap:
            merged = merged[-(chunk_size + chunk_overlap):].strip()
        overlapped.append(merged)
    return overlapped


def chunk_page_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    base_metadata: dict[str, Any],
) -> list[Chunk]:
    """
    Chunk the text of a single page (or document) into overlapping Chunks.

    `base_metadata` is copied onto every chunk, with `chunk_index` added.
    """
    raw_pieces = _split_text(text.strip(), chunk_size, _SEPARATORS)
    pieces = _add_overlap(raw_pieces, chunk_size, chunk_overlap)

    chunks = []
    for idx, piece in enumerate(pieces):
        meta = dict(base_metadata)
        meta["chunk_index"] = idx
        chunks.append(Chunk(text=piece, metadata=meta))
    return chunks

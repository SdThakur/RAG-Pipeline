"""
LLM integration using Google Gemini via the `google-genai` SDK.

Builds a grounded prompt from retrieved chunks and generates an answer with
inline source citations like [1], [2], referencing the retrieved chunk list.

If no GEMINI_API_KEY is configured, `generate_answer` falls back to a simple
extractive response built directly from the retrieved chunks, so the API
remains usable (e.g. for testing retrieval) without an LLM key.
"""

import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        if not settings.gemini_api_key:
            return None
        from google import genai

        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def _build_prompt(question: str, chunks: list[dict[str, Any]], history: list[dict[str, str]]) -> str:
    context_blocks = []
    for i, hit in enumerate(chunks, start=1):
        meta = hit["metadata"]
        source = meta.get("source_file", "unknown")
        page = meta.get("page", "?")
        context_blocks.append(f"[{i}] (source: {source}, page: {page})\n{hit['text']}")

    context = "\n\n".join(context_blocks) if context_blocks else "(no relevant context found)"

    history_text = ""
    if history:
        turns = []
        for turn in history[-6:]:  # cap conversation memory
            role = "User" if turn["role"] == "user" else "Assistant"
            turns.append(f"{role}: {turn['content']}")
        history_text = "Conversation so far:\n" + "\n".join(turns) + "\n\n"

    return (
        "You are a helpful assistant answering questions about the user's documents. "
        "Use ONLY the context below to answer. If the context doesn't contain the "
        "answer, say you don't have enough information in the documents. "
        "Cite sources inline using [1], [2], etc. matching the numbered context blocks.\n\n"
        f"Context:\n{context}\n\n"
        f"{history_text}"
        f"Question: {question}\n\n"
        "Answer:"
    )


def _fallback_answer(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return (
            "I couldn't find any relevant information in the indexed documents "
            "to answer this question."
        )
    snippets = "\n\n".join(f"[{i}] {hit['text'][:300]}" for i, hit in enumerate(chunks, start=1))
    return (
        "No LLM is configured (GEMINI_API_KEY not set), so here are the most "
        f"relevant passages found instead:\n\n{snippets}"
    )


def generate_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Generate an answer to `question` grounded in `chunks` (from vectorstore.query),
    optionally taking prior conversation `history` into account.

    Returns: {"answer": str, "sources": [...], "used_llm": bool}
    """
    history = history or []
    client = _get_client()

    sources = [
        {
            "index": i,
            "document_id": hit["metadata"].get("document_id"),
            "source_file": hit["metadata"].get("source_file"),
            "page": hit["metadata"].get("page"),
            "score": round(hit["score"], 4),
            "text": hit["text"],
        }
        for i, hit in enumerate(chunks, start=1)
    ]

    if client is None:
        return {"answer": _fallback_answer(chunks), "sources": sources, "used_llm": False}

    prompt = _build_prompt(question, chunks, history)

    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
        )
        answer_text = response.text or "(empty response from model)"
    except Exception:
        logger.exception("Gemini generation failed; falling back to extractive answer")
        return {
            "answer": _fallback_answer(chunks) + "\n\n(Note: LLM call failed; showing retrieved passages.)",
            "sources": sources,
            "used_llm": False,
        }

    return {"answer": answer_text, "sources": sources, "used_llm": True}


def is_llm_configured() -> bool:
    return _get_client() is not None

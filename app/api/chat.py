"""Chat (RAG Q&A) and semantic search endpoints."""

from fastapi import APIRouter

from app.models import (
    ChatRequest,
    ChatResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SourceChunk,
)
from app.rag.pipeline import ask
from app.rag.vectorstore import query as vector_query

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    history = [turn.model_dump() for turn in request.history] if request.history else None

    result = ask(
        question=request.question,
        document_ids=request.document_ids,
        history=history,
        top_k=request.top_k,
    )

    return ChatResponse(
        answer=result["answer"],
        sources=[SourceChunk(**s) for s in result["sources"]],
        used_llm=result["used_llm"],
        retrieved_chunks=result["retrieved_chunks"],
    )


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    hits = vector_query(
        request.query,
        top_k=request.top_k,
        document_ids=request.document_ids,
        score_threshold=request.score_threshold,
    )

    results = [
        SearchHit(
            text=hit["text"],
            score=round(hit["score"], 4),
            document_id=hit["metadata"].get("document_id"),
            source_file=hit["metadata"].get("source_file"),
            page=hit["metadata"].get("page"),
            chunk_index=hit["metadata"].get("chunk_index"),
        )
        for hit in hits
    ]

    return SearchResponse(query=request.query, results=results)

"""
RAG MVP - FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive API documentation.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api import chat, documents
from app.config import settings
from app.models import CollectionStats
from app.rag.embeddings import is_using_fallback_embedder
from app.rag.llm import is_llm_configured
from app.rag.vectorstore import collection_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title=settings.api_title, version=settings.api_version)

# Permissive CORS for local development. Tighten this for production
# (restrict allow_origins to your actual frontend domain(s)).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/")
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats", response_model=CollectionStats)
async def stats():
    base = collection_stats()
    return CollectionStats(
        **base,
        embedding_model=settings.embedding_model_name,
        using_fallback_embedder=is_using_fallback_embedder(),
        llm_configured=is_llm_configured(),
    )

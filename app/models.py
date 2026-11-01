"""Pydantic request/response models for the API."""

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int


class DocumentInfo(BaseModel):
    document_id: str
    filename: str | None = None
    page_count: int | None = None
    chunk_count: int


class UploadResponse(BaseModel):
    status: str
    document: DocumentSummary


class ChatTurn(BaseModel):
    role: str = Field(description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    question: str
    document_ids: list[str] | None = Field(
        default=None, description="Restrict retrieval to these document IDs. Omit to search all documents."
    )
    history: list[ChatTurn] | None = Field(default=None, description="Prior conversation turns for follow-ups")
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceChunk(BaseModel):
    index: int
    document_id: str | None = None
    source_file: str | None = None
    page: int | None = None
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    used_llm: bool
    retrieved_chunks: int


class SearchRequest(BaseModel):
    query: str
    document_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = None


class SearchHit(BaseModel):
    text: str
    score: float
    document_id: str | None = None
    source_file: str | None = None
    page: int | None = None
    chunk_index: int | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


class IngestionTask(BaseModel):
    document_id: str
    filename: str
    status: str  # pending, processing, completed, failed
    created_at: str
    completed_at: str | None = None
    error: str | None = None
    result: DocumentSummary | None = None


class UploadAcceptedResponse(BaseModel):
    status: str  # "accepted"
    document_id: str
    message: str


class CollectionStats(BaseModel):
    collection_name: str
    total_chunks: int
    documents_indexed: int
    embedding_model: str
    using_fallback_embedder: bool
    llm_configured: bool

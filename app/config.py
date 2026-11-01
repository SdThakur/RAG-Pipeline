"""
Centralized configuration for the RAG MVP.

All settings can be overridden via environment variables or a `.env` file
placed in the project root (see .env.example).
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Storage paths ---
    upload_dir: Path = BASE_DIR / "uploaded_docs"
    chroma_dir: Path = BASE_DIR / "chroma_data"

    # --- Embedding model ---
    # all-MiniLM-L6-v2 -> 384-dim embeddings, fast and good quality for an MVP.
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # --- Chunking ---
    chunk_size: int = 800        # characters per chunk
    chunk_overlap: int = 150     # character overlap between consecutive chunks

    # --- Retrieval ---
    top_k: int = 4
    similarity_threshold: float = 0.0  # cosine similarity floor (0 disables filtering)
    enable_hybrid_search: bool = True  # combine dense vectors + BM25 keyword search via RRF

    # --- Vector store ---
    collection_name: str = "documents"

    # --- LLM (Google Gemini via google-genai) ---
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    # --- API ---
    api_title: str = "RAG MVP API"
    api_version: str = "0.1.0"
    max_upload_mb: int = 25


settings = Settings()

# Ensure storage directories exist on import.
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.chroma_dir.mkdir(parents=True, exist_ok=True)

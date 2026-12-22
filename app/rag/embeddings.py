"""
Embedding generation using sentence-transformers (all-MiniLM-L6-v2 by default).

The model is loaded once (lazily) and reused as a singleton, since loading
it is the most expensive part of startup.

Offline fallback
-----------------
If the model cannot be downloaded (e.g. no network access to huggingface.co,
such as in a sandboxed environment), this module automatically falls back to
a deterministic local hashing-based embedder so the rest of the pipeline can
still be developed/tested. This fallback is NOT suitable for real semantic
search quality -- it exists purely so the system runs end-to-end without
network access. In a normal environment with internet access, the real
sentence-transformers model is used automatically.
"""

import hashlib
import logging
import threading
import time
from functools import lru_cache

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Dimensionality used by the offline fallback embedder. all-MiniLM-L6-v2
# produces 384-dim vectors, so we match that for drop-in compatibility.
_FALLBACK_DIM = 384

_using_fallback = False
_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_embedding_model():
    """
    Load and return the sentence-transformers model, or None if it can't be
    loaded (network unavailable) -- in which case the offline fallback is used.
    """
    global _using_fallback
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model '%s'...", settings.embedding_model_name)
        start = time.perf_counter()
        model = SentenceTransformer(settings.embedding_model_name)
        logger.info("Embedding model loaded in %.2fs", time.perf_counter() - start)
        return model
    except Exception:
        _using_fallback = True
        logger.warning(
            "Could not load embedding model '%s' (likely no network access to "
            "huggingface.co). Falling back to a local hashing-based embedder. "
            "This fallback is for offline testing only -- real deployments "
            "should run with network access so the real model loads.",
            settings.embedding_model_name,
        )
        return None


def get_embedding_model():
    """
    Return the shared embedding model (see `_load_embedding_model`).

    The lock matters: lru_cache alone lets concurrent first calls each load the
    model, and a load that fails that way switches the app to the fallback.
    """
    with _load_lock:
        return _load_embedding_model()


def _hashing_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic, dependency-free embedding via feature hashing (offline fallback only)."""
    vectors = []
    for text in texts:
        vec = np.zeros(_FALLBACK_DIM, dtype=np.float64)
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest, 16) % _FALLBACK_DIM
            sign = 1.0 if int(digest, 16) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vectors.append(vec.tolist())
    return vectors


def embed_texts(texts: list[str], batch_size: int = 32, max_retries: int = 2) -> list[list[float]]:
    """
    Embed a batch of texts, returning a list of float vectors.

    Includes simple retry logic in case of transient failures during
    model inference (e.g. resource contention). Falls back to a local
    hashing embedder if the real model is unavailable (see module docstring).
    """
    if not texts:
        return []

    model = get_embedding_model()

    if model is None:
        return _hashing_embed(texts)

    for attempt in range(1, max_retries + 2):
        try:
            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return embeddings.tolist()
        except Exception:
            if attempt > max_retries:
                raise
            logger.warning("Embedding attempt %d failed, retrying...", attempt, exc_info=True)
            time.sleep(0.5 * attempt)

    return []  # unreachable, satisfies type checkers


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def is_using_fallback_embedder() -> bool:
    """Returns True if the offline hashing fallback is active instead of the real model."""
    get_embedding_model()  # ensure attempted load has happened
    return _using_fallback

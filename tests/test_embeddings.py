import sys
import threading
import time
from types import SimpleNamespace

from app.rag import embeddings
from app.rag.embeddings import _hashing_embed, embed_query, embed_texts, get_embedding_model


def _force_fallback():
    """Clear the cached model so the next call triggers a fresh load attempt."""
    embeddings._load_embedding_model.cache_clear()


def test_embed_texts_returns_correct_dimensions():
    _force_fallback()
    vectors = embed_texts(["hello world", "another sentence", "a third one"])

    assert len(vectors) == 3
    for vec in vectors:
        assert len(vec) == 384


def test_embed_empty_list_returns_empty():
    vectors = embed_texts([])
    assert vectors == []


def test_embed_query_returns_single_vector():
    _force_fallback()
    vec = embed_query("what is the capital of France?")

    assert isinstance(vec, list)
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)


def test_fallback_embedder_is_deterministic():
    v1 = _hashing_embed(["the quick brown fox"])[0]
    v2 = _hashing_embed(["the quick brown fox"])[0]

    assert v1 == v2


def test_fallback_embedder_different_texts_differ():
    v1 = _hashing_embed(["the quick brown fox"])[0]
    v2 = _hashing_embed(["completely unrelated text about bananas"])[0]

    assert v1 != v2


def test_concurrent_first_calls_load_the_model_once(monkeypatch):
    loads = []

    def slow_model(name):
        loads.append(name)
        time.sleep(0.2)  # long enough for the other threads to arrive
        return object()

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=slow_model))
    _force_fallback()
    models = []
    threads = [threading.Thread(target=lambda: models.append(get_embedding_model())) for _ in range(4)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(loads) == 1
        assert len(models) == 4 and len(set(map(id, models))) == 1
    finally:
        _force_fallback()  # don't leave the fake model cached for other tests

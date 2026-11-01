from unittest.mock import MagicMock, patch

import pytest

from app.rag import llm
from app.rag.llm import _build_prompt, _fallback_answer, generate_answer


@pytest.fixture(autouse=True)
def reset_llm_client():
    """Reset the cached LLM client before and after each test."""
    llm._client = None
    yield
    llm._client = None


def _make_chunks(texts=None):
    """Helper to build realistic chunk dicts matching vectorstore.query format."""
    if texts is None:
        texts = [
            "Employees traveling internationally must book flights at least 14 days in advance.",
            "The maximum daily meal allowance for international travel is 75 dollars.",
        ]
    return [
        {
            "text": text,
            "metadata": {
                "document_id": f"doc{i}",
                "source_file": f"policy{i}.pdf",
                "page": i + 1,
            },
            "score": round(0.95 - i * 0.05, 4),
        }
        for i, text in enumerate(texts)
    ]


def test_build_prompt_includes_context_and_question():
    chunks = _make_chunks()
    prompt = _build_prompt("What is the meal allowance?", chunks, history=[])

    assert "Question: What is the meal allowance?" in prompt
    assert "[1]" in prompt
    assert "[2]" in prompt
    assert "14 days" in prompt
    assert "75 dollars" in prompt
    assert "source: policy0.pdf" in prompt
    assert "page: 1" in prompt


def test_build_prompt_includes_history():
    chunks = _make_chunks()
    history = [
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Second question."},
        {"role": "assistant", "content": "Second answer."},
        {"role": "user", "content": "Third question."},
        {"role": "assistant", "content": "Third answer."},
        {"role": "user", "content": "Fourth question."},
        {"role": "assistant", "content": "Fourth answer."},
    ]
    prompt = _build_prompt("Any more?", chunks, history=history)

    assert "Conversation so far:" in prompt
    # history[-6:] keeps items at indices 2..7 (last 6 turns)
    assert "First question." not in prompt
    assert "First answer." not in prompt
    assert "Third question." in prompt
    assert "Fourth answer." in prompt


def test_build_prompt_with_no_chunks():
    prompt = _build_prompt("What is in the docs?", [], history=[])

    assert "(no relevant context found)" in prompt
    assert "Question: What is in the docs?" in prompt


def test_fallback_answer_with_no_chunks():
    answer = _fallback_answer([])

    assert "couldn't find" in answer.lower()


def test_fallback_answer_with_chunks():
    chunks = _make_chunks()
    answer = _fallback_answer(chunks)

    assert "No LLM is configured" in answer
    assert "[1]" in answer
    assert "[2]" in answer
    assert "14 days" in answer
    assert "75 dollars" in answer


def test_generate_answer_without_api_key(monkeypatch):
    monkeypatch.setattr("app.config.settings.gemini_api_key", None)
    chunks = _make_chunks()

    result = generate_answer("What is the meal allowance?", chunks)

    assert result["used_llm"] is False
    assert "No LLM is configured" in result["answer"] or "couldn't find" in result["answer"]
    assert len(result["sources"]) == 2
    assert result["sources"][0]["document_id"] == "doc0"
    assert result["sources"][0]["source_file"] == "policy0.pdf"
    assert result["sources"][0]["page"] == 1
    assert result["sources"][0]["score"] == 0.95


def test_generate_answer_with_mocked_gemini(monkeypatch):
    monkeypatch.setattr("app.config.settings.gemini_api_key", "fake-key-12345")

    mock_response = MagicMock()
    mock_response.text = "The meal allowance is 75 dollars [1]."

    mock_client_instance = MagicMock()
    mock_client_instance.models.generate_content.return_value = mock_response

    mock_genai = MagicMock()
    mock_genai.Client.return_value = mock_client_instance

    mock_google = MagicMock()
    mock_google.genai = mock_genai

    with patch.dict("sys.modules", {"google": mock_google, "google.genai": mock_genai}):
        chunks = _make_chunks()
        result = generate_answer("What is the meal allowance?", chunks)

    assert result["used_llm"] is True
    assert result["answer"] == "The meal allowance is 75 dollars [1]."
    assert len(result["sources"]) == 2
    assert result["sources"][0]["source_file"] == "policy0.pdf"
    mock_client_instance.models.generate_content.assert_called_once()


def test_generate_answer_handles_api_error(monkeypatch):
    monkeypatch.setattr("app.config.settings.gemini_api_key", "fake-key-12345")

    mock_client_instance = MagicMock()
    mock_client_instance.models.generate_content.side_effect = RuntimeError("API quota exceeded")

    mock_genai = MagicMock()
    mock_genai.Client.return_value = mock_client_instance

    mock_google = MagicMock()
    mock_google.genai = mock_genai

    with patch.dict("sys.modules", {"google": mock_google, "google.genai": mock_genai}):
        chunks = _make_chunks()
        result = generate_answer("What is the meal allowance?", chunks)

    assert result["used_llm"] is False
    assert "LLM call failed" in result["answer"]
    assert len(result["sources"]) == 2
    assert result["sources"][1]["document_id"] == "doc1"

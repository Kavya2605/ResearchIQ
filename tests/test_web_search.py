
import requests
import pytest
from unittest.mock import MagicMock

from src.tools.web_search import TavilyWebSearch


@pytest.fixture
def tavily_client():
    client = MagicMock()
    client.search.return_value = {
        "results": [
            {
                "title": "Retrieval-Augmented Generation",
                "url": "https://example.com/rag",
                "content": "RAG combines retrieval with language generation.",
                "score": 0.92,
                "published_date": "2026-01-10",
            }
        ]
    }
    return client


def test_web_search_success(tavily_client):
    tool = TavilyWebSearch(client=tavily_client)

    result = tool.search("What is RAG?")

    assert result["status"] == "success"
    assert result["result_count"] == 1
    assert result["evidence"][0]["source_type"] == "web"
    assert result["evidence"][0]["url"] == "https://example.com/rag"


def test_web_search_no_results(tavily_client):
    tavily_client.search.return_value = {"results": []}
    tool = TavilyWebSearch(client=tavily_client)

    result = tool.search("Unknown topic")

    assert result["status"] == "no_results"
    assert result["result_count"] == 0


def test_empty_query(tavily_client):
    tool = TavilyWebSearch(client=tavily_client)

    with pytest.raises(ValueError):
        tool.search("")


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    tool = TavilyWebSearch(api_key=None, client=None)

    result = tool.search("What is RAG?")

    assert result["status"] == "unavailable"
    assert result["evidence"] == []


def test_timeout_retries_then_succeeds(tavily_client, monkeypatch):
    tavily_client.search.side_effect = [
        TimeoutError("Request timed out"),
        {
            "results": [
                {
                    "title": "RAG guide",
                    "url": "https://example.com/rag",
                    "content": "RAG retrieves supporting information.",
                    "score": 0.9,
                }
            ]
        },
    ]

    monkeypatch.setattr("src.tools.web_search.time.sleep", lambda _: None)

    tool = TavilyWebSearch(
        client=tavily_client,
        max_retries=1,
    )

    result = tool.search("Explain RAG")

    assert result["status"] == "success"
    assert tavily_client.search.call_count == 2


def test_timeout_retries_exhausted(tavily_client, monkeypatch):
    tavily_client.search.side_effect = TimeoutError("Timeout")

    monkeypatch.setattr("src.tools.web_search.time.sleep", lambda _: None)

    tool = TavilyWebSearch(
        client=tavily_client,
        max_retries=1,
    )

    result = tool.search("Explain RAG")

    assert result["status"] == "error"
    assert result["result_count"] == 0
    assert tavily_client.search.call_count == 2


def test_authentication_error_is_not_retried(tavily_client):
    tavily_client.search.side_effect = RuntimeError("Unauthorized")

    tool = TavilyWebSearch(
        client=tavily_client,
        max_retries=1,
    )

    result = tool.search("Explain RAG")

    assert result["status"] == "error"
    assert tavily_client.search.call_count == 1


def test_invalid_result_is_skipped(tavily_client):
    tavily_client.search.return_value = {
        "results": [
            {"title": "Missing content", "url": "https://example.com"},
            {
                "title": "Valid result",
                "url": "https://example.com/valid",
                "content": "This is valid evidence.",
                "score": 0.8,
            },
        ]
    }

    tool = TavilyWebSearch(client=tavily_client)
    result = tool.search("Test query")

    assert result["result_count"] == 1
    assert result["evidence"][0]["title"] == "Valid result"

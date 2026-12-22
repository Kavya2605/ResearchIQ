
import pytest

from src.agents.rewriter import QueryRewriter


@pytest.fixture
def rewriter():
    return QueryRewriter(max_retries=1)


def test_successful_rewrite(rewriter):
    result = rewriter.rewrite(
        "Explain RAG architecture",
        missing_terms=["vector database", "retrieval"],
    )

    assert result.rewritten is True
    assert "vector database" in result.rewritten_query
    assert result.retry_count == 1


def test_empty_question(rewriter):
    with pytest.raises(ValueError):
        rewriter.rewrite("")


def test_no_missing_terms(rewriter):
    result = rewriter.rewrite(
        "Explain RAG",
        missing_terms=[],
    )

    assert result.rewritten is False
    assert result.rewritten_query == "Explain RAG"


def test_maximum_retry_limit(rewriter):
    result = rewriter.rewrite(
        "Explain RAG",
        missing_terms=["retrieval"],
        retry_count=1,
    )

    assert result.rewritten is False
    assert result.retry_count == 1


def test_duplicate_terms_removed(rewriter):
    result = rewriter.rewrite(
        "Explain RAG",
        missing_terms=["retrieval", "retrieval", "generation"],
    )

    assert result.rewritten_query.count("retrieval") == 1


def test_existing_terms_not_repeated(rewriter):
    result = rewriter.rewrite(
        "Explain RAG retrieval",
        missing_terms=["retrieval", "generation"],
    )

    assert result.rewritten is True
    assert result.rewritten_query.count("retrieval") == 1


def test_negative_retry_rejected(rewriter):
    with pytest.raises(ValueError):
        rewriter.rewrite(
            "Explain RAG",
            missing_terms=["retrieval"],
            retry_count=-1,
        )


def test_no_duplicate_rewrite(rewriter):
    result = rewriter.rewrite(
        "Explain RAG retrieval",
        missing_terms=["retrieval"],
    )

    assert result.rewritten is False
    assert result.rewritten_query == "Explain RAG retrieval"

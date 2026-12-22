
import pytest

from src.agents.evidence import EvidenceItem, EvidenceNormalizer


@pytest.fixture
def document_result():
    return [
        {
            "content": "RAG retrieves relevant documents.",
            "source_type": "documents",
            "source_id": "chunk_1",
            "source_name": "rag.pdf",
            "page": 2,
            "distance": 0.25,
            "metadata": {"page": 2},
        }
    ]


@pytest.fixture
def web_result():
    return {
        "status": "success",
        "evidence": [
            {
                "content": "RAG combines retrieval and generation.",
                "source_type": "web",
                "source_id": "https://example.com/rag",
                "source_name": "RAG Guide",
                "title": "RAG Guide",
                "url": "https://example.com/rag",
                "score": 0.91,
                "metadata": {},
            }
        ],
    }


@pytest.fixture
def database_result():
    return {
        "status": "success",
        "evidence": [
            {
                "content": '{"topic": "RAG", "score": 0.95}',
                "source_type": "database",
                "source_id": "sqlite_row_0",
                "source_name": "researchiq.db",
                "metadata": {"columns": ["topic", "score"]},
            }
        ],
    }


def test_document_normalization(document_result):
    items = EvidenceNormalizer.normalize_results(document_result)

    assert len(items) == 1
    assert isinstance(items[0], EvidenceItem)
    assert items[0].source_type == "documents"
    assert items[0].distance == 0.25


def test_web_normalization(web_result):
    items = EvidenceNormalizer.normalize_results(web_result)

    assert len(items) == 1
    assert items[0].source_type == "web"
    assert items[0].relevance_score == 0.91
    assert items[0].url == "https://example.com/rag"


def test_database_normalization(database_result):
    items = EvidenceNormalizer.normalize_results(database_result)

    assert len(items) == 1
    assert items[0].source_type == "database"


def test_merge_three_sources(
    document_result, web_result, database_result
):
    items = EvidenceNormalizer.merge(
        document_result,
        web_result,
        database_result,
    )

    assert len(items) == 3
    assert {
        item.source_type for item in items
    } == {"documents", "web", "database"}


def test_duplicate_evidence_removed():
    record = {
        "content": "RAG information",
        "source_type": "documents",
        "source_id": "chunk_1",
        "source_name": "rag.pdf",
    }

    items = EvidenceNormalizer.merge([record], [record])

    assert len(items) == 1


def test_error_result_returns_empty():
    result = {
        "status": "error",
        "evidence": [],
    }

    assert EvidenceNormalizer.normalize_results(result) == []


def test_unavailable_result_returns_empty():
    result = {
        "status": "unavailable",
        "evidence": [],
    }

    assert EvidenceNormalizer.normalize_results(result) == []


def test_invalid_evidence_rejected():
    invalid_record = {
        "content": "",
        "source_type": "documents",
        "source_id": "chunk_1",
        "source_name": "rag.pdf",
    }

    with pytest.raises(ValueError):
        EvidenceNormalizer.normalize_item(invalid_record)


def test_unknown_source_rejected():
    invalid_record = {
        "content": "Some information",
        "source_type": "unknown",
        "source_id": "123",
        "source_name": "unknown source",
    }

    with pytest.raises(ValueError):
        EvidenceNormalizer.normalize_item(invalid_record)

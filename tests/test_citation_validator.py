
import pytest

from src.agents.citation_validator import CitationValidator


@pytest.fixture
def validator():
    return CitationValidator(min_overlap=0.20)


@pytest.fixture
def evidence():
    return [
        {
            "evidence_id": "E1",
            "source_type": "documents",
            "source_id": "doc_001",
            "source_name": "RAG Notes",
            "title": "Vector Database",
            "content": (
                "A vector database stores vector embeddings "
                "and supports similarity search."
            ),
            "page": 5,
        }
    ]


def test_valid_citation(validator, evidence):
    claims = [
        {
            "text": (
                "A vector database stores vector embeddings "
                "and supports similarity search."
            ),
            "evidence_ids": ["E1"],
        }
    ]

    result = validator.validate(claims, evidence)

    assert result.status == "success"
    assert result.valid_claims == 1
    assert result.invalid_claims == 0
    assert result.results[0].cited_evidence[0].evidence_id == "E1"
    assert result.results[0].cited_evidence[0].page == 5


def test_missing_citation(validator, evidence):
    claims = [
        {
            "text": "A vector database supports similarity search.",
            "evidence_ids": [],
        }
    ]

    result = validator.validate(claims, evidence)

    assert result.status == "invalid"
    assert result.invalid_claims == 1
    assert "Claim has no citation." in result.results[0].issues


def test_unknown_evidence_id(validator, evidence):
    claims = [
        {
            "text": "A vector database supports similarity search.",
            "evidence_ids": ["E99"],
        }
    ]

    result = validator.validate(claims, evidence)

    assert result.status == "invalid"
    assert result.results[0].unknown_evidence_ids == ["E99"]


def test_incomplete_source_metadata(validator):
    claims = [
        {
            "text": "A vector database stores embeddings.",
            "evidence_ids": ["E1"],
        }
    ]

    evidence_items = [
        {
            "evidence_id": "E1",
            "source_type": "documents",
            "content": "A vector database stores embeddings.",
        }
    ]

    result = validator.validate(claims, evidence_items)

    assert result.status == "needs_review"
    assert result.claims_needing_review == 1


def test_low_text_overlap_requires_review(validator):
    claims = [
        {
            "text": "Neural networks improve medical diagnosis.",
            "evidence_ids": ["E1"],
        }
    ]

    evidence_items = [
        {
            "evidence_id": "E1",
            "source_type": "documents",
            "source_name": "Research Notes",
            "content": "Vector databases support similarity search.",
        }
    ]

    result = validator.validate(claims, evidence_items)

    assert result.status == "needs_review"
    assert result.results[0].support_status == "needs_review"


def test_duplicate_citations_are_deduplicated(validator, evidence):
    claims = [
        {
            "text": "A vector database supports similarity search.",
            "evidence_ids": ["E1", "E1"],
        }
    ]

    result = validator.validate(claims, evidence)

    assert result.total_claims == 1
    assert len(result.results[0].cited_evidence) == 1


def test_invalid_overlap_threshold():
    with pytest.raises(ValueError):
        CitationValidator(min_overlap=1.5)

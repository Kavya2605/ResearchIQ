
import pytest

from src.agents.grader import EvidenceGrader


@pytest.fixture
def grader():
    return EvidenceGrader()


def test_sufficient_evidence(grader):
    evidence = [
        {
            "content": (
                "Retrieval augmented generation combines "
                "information retrieval with language generation."
            )
        }
    ]

    result = grader.grade(
        "Explain retrieval augmented generation",
        evidence,
    )

    assert result.status == "sufficient"
    assert result.needs_retry is False
    assert result.relevance_score >= 0.50


def test_weak_evidence(grader):
    evidence = [
        {"content": "Retrieval systems find relevant information."}
    ]

    result = grader.grade(
        "Explain retrieval augmented generation",
        evidence,
    )

    assert result.status == "weak"
    assert result.needs_retry is True


def test_insufficient_evidence(grader):
    evidence = [
        {"content": "The weather is sunny today."}
    ]

    result = grader.grade(
        "Explain retrieval augmented generation",
        evidence,
    )

    assert result.status == "insufficient"
    assert result.needs_retry is True


def test_empty_evidence(grader):
    result = grader.grade(
        "Explain retrieval augmented generation",
        [],
    )

    assert result.status == "insufficient"
    assert result.evidence_count == 0


def test_empty_question(grader):
    with pytest.raises(ValueError):
        grader.grade("", [])


def test_matched_and_missing_terms(grader):
    result = grader.grade(
        "Explain retrieval augmented generation",
        [{"content": "Retrieval augmented generation uses documents."}],
    )

    assert "retrieval" in result.matched_terms
    assert "generation" in result.matched_terms
    assert "explain" not in result.matched_terms


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        EvidenceGrader(
            sufficient_threshold=0.2,
            weak_threshold=0.5,
        )


def test_grade_plan(grader):
    questions = [
        {"question": "Explain retrieval augmented generation"},
        {"question": "Explain vector database indexing"},
    ]

    evidence = [
        {
            "content": (
                "Retrieval augmented generation combines retrieval "
                "and language generation."
            )
        }
    ]

    results = grader.grade_plan(questions, evidence)

    assert len(results) == 2
    assert results[0].status == "sufficient"
    assert results[1].status == "insufficient"

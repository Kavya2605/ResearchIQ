"""Add these tests to tests/test_grader.py and tests/test_graph.py, or run as a file."""

from src.agents.grader import EvidenceGrader
from src.agents.graph import route_after_grading, route_after_rewrite


def test_grader_normalizes_retrieval_inflections():
    result = EvidenceGrader().grade(
        "Explain retrieval systems",
        [{"content": "The system is retrieving relevant documents."}],
    )
    assert "retrieval" in result.matched_terms
    assert result.status == "sufficient"


def test_mixed_evidence_routes_to_partial_answer_after_retry_limit():
    state = {
        "status": "evidence_partial",
        "evidence_grade": {
            "all_sufficient": False,
            "partial_supported": True,
        },
        "retry_count": 1,
        "max_retries": 1,
    }
    assert route_after_grading(state) == "generate_partial"


def test_partial_evidence_can_generate_when_rewrite_is_unavailable():
    state = {
        "retry_sub_questions": [],
        "evidence_grade": {"partial_supported": True},
    }
    assert route_after_rewrite(state) == "generate_partial"


def test_all_weak_evidence_still_stops_after_retry_limit():
    state = {
        "status": "evidence_insufficient",
        "evidence_grade": {
            "all_sufficient": False,
            "partial_supported": False,
        },
        "retry_count": 1,
        "max_retries": 1,
    }
    assert route_after_grading(state) == "end"

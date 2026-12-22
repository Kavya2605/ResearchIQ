
from src.agents.graph import (
    route_after_planner,
    route_after_retrieval,
    route_after_grading,
    route_after_rewrite,
)


def test_planner_success_routes_to_retrieval():
    state = {"status": "planning_completed"}

    assert route_after_planner(state) == "retrieve"


def test_planner_failure_stops():
    state = {"status": "failed"}

    assert route_after_planner(state) == "end"


def test_retrieval_success_routes_to_grading():
    state = {"status": "retrieval_completed"}

    assert route_after_retrieval(state) == "grade"


def test_retrieval_failure_stops():
    state = {"status": "failed"}

    assert route_after_retrieval(state) == "end"


def test_sufficient_evidence_finishes():
    state = {
        "status": "evidence_sufficient",
        "evidence_grade": {
            "all_sufficient": True
        },
        "retry_count": 0,
        "max_retries": 1,
    }

    assert route_after_grading(state) == "generate"


def test_insufficient_evidence_routes_to_rewrite():
    state = {
        "status": "evidence_insufficient",
        "evidence_grade": {
            "all_sufficient": False
        },
        "retry_count": 0,
        "max_retries": 1,
    }

    assert route_after_grading(state) == "rewrite"


def test_retry_limit_stops_workflow():
    state = {
        "status": "evidence_insufficient",
        "evidence_grade": {
            "all_sufficient": False
        },
        "retry_count": 1,
        "max_retries": 1,
    }

    assert route_after_grading(state) == "end"


def test_rewrite_routes_to_retrieval():
    state = {
        "retry_sub_questions": [
            {"question": "Rewritten research question"}
        ]
    }

    assert route_after_rewrite(state) == "retrieve"


def test_empty_rewrite_stops():
    state = {"retry_sub_questions": []}

    assert route_after_rewrite(state) == "end"

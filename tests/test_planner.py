
import pytest

from unittest.mock import MagicMock

from pydantic import ValidationError

from src.agents.planner import (
    ResearchPlan,
    ResearchPlanner,
    SubQuestion
)

from src.agents.graph import run_research


# -------------------------------
# Sample valid plan
# -------------------------------

def sample_plan():

    return ResearchPlan(
        sub_questions=[
            SubQuestion(
                question="What is RAG?",
                source="documents",
                reason="Technical documentation"
            ),
            SubQuestion(
                question="What are RAG implementation costs?",
                source="web",
                reason="External cost information"
            ),
            SubQuestion(
                question="What is the business adoption rate?",
                source="database",
                reason="Structured business records"
            )
        ]
    )


# -------------------------------
# Test 1: Valid Pydantic schema
# -------------------------------

def test_valid_research_plan():

    plan = sample_plan()

    assert len(plan.sub_questions) == 3

    assert plan.sub_questions[0].source == (
        "documents"
    )


# -------------------------------
# Test 2: Invalid source
# -------------------------------

def test_invalid_source():

    with pytest.raises(ValidationError):

        SubQuestion(
            question="Explain RAG architecture",
            source="invalid_source",
            reason="Testing invalid source"
        )


# -------------------------------
# Test 3: Empty question
# -------------------------------

def test_empty_question():

    planner = ResearchPlanner()

    with pytest.raises(ValueError):

        planner.create_plan("")


# -------------------------------
# Test 4: Planner success
# -------------------------------

def test_planner_success(monkeypatch):

    planner = ResearchPlanner()

    mock_response = {
        "message": {
            "content": sample_plan().model_dump_json()
        }
    }

    mock_client = MagicMock()

    mock_client.chat.return_value = mock_response

    planner.client = mock_client

    plan, elapsed = planner.create_plan(
        "Compare RAG and fine-tuning"
    )

    assert len(plan.sub_questions) == 3

    assert elapsed >= 0

    mock_client.chat.assert_called_once()


# -------------------------------
# Test 5: Invalid model output
# -------------------------------

def test_invalid_model_output():

    planner = ResearchPlanner()

    mock_client = MagicMock()

    mock_client.chat.return_value = {
        "message": {
            "content": '{"invalid": "output"}'
        }
    }

    planner.client = mock_client

    with pytest.raises(RuntimeError):

        planner.create_plan(
            "Explain Agentic RAG"
        )


# -------------------------------
# Test 6: Model failure
# -------------------------------

def test_model_failure():

    planner = ResearchPlanner()

    mock_client = MagicMock()

    mock_client.chat.side_effect = Exception(
        "Simulated connection failure"
    )

    planner.client = mock_client

    with pytest.raises(RuntimeError):

        planner.create_plan(
            "Explain RAG"
        )

from src.agents import graph as graph_module



def test_graph_success(monkeypatch):

    plan = sample_plan()

    monkeypatch.setattr(
        graph_module.planner,
        "create_plan",
        lambda question: (plan, 2.5)
    )

    result = run_research(
        "Compare RAG and fine-tuning"
    )

    # Planner must execute successfully.
    assert result["plan"] == plan.model_dump()
    assert len(result["sub_questions"]) > 0

    # The workflow should continue to retrieval.
    assert result["status"] in {
        "evidence_sufficient",
        "insufficient_evidence",
    }

    # Planner execution must be recorded.
    assert any(
        item["node"] == "planner"
        and item["status"] == "success"
        for item in result["execution_trace"]
    )


def test_graph_handles_planner_failure(monkeypatch):

    def raise_error(question):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        graph_module.planner,
        "create_plan",
        raise_error
    )

    result = run_research(
        "Explain Agentic RAG"
    )

    assert result["status"] == "failed"

    assert "Model unavailable" in result["error"]

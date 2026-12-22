
from types import SimpleNamespace

from src.agents.answer_generator import AnswerGenerator


def make_generator():
    return AnswerGenerator()


def mock_response(content):
    return SimpleNamespace(
        message=SimpleNamespace(content=content)
    )


def test_successful_answer_generation(monkeypatch):
    generator = make_generator()

    output = """
    {
        "claims": [
            {
                "text": "Vector databases store and retrieve vector embeddings.",
                "evidence_ids": ["E1"]
            }
        ],
        "limitations": []
    }
    """

    monkeypatch.setattr(
        generator.client,
        "chat",
        lambda **kwargs: mock_response(output),
    )

    evidence = [
        {
            "source_type": "documents",
            "source_name": "Research Notes",
            "title": "Vector Databases",
            "content": "Vector databases store and retrieve vector embeddings.",
        }
    ]

    result = generator.generate(
        "What are vector databases?",
        evidence,
    )

    assert result.status == "success"
    assert len(result.claims) == 1
    assert result.claims[0].evidence_ids == ["E1"]
    assert result.evidence_count == 1


def test_empty_question():
    result = make_generator().generate("", [])

    assert result.status == "error"
    assert "empty" in result.error.lower()


def test_no_evidence():
    result = make_generator().generate(
        "Explain vector databases",
        [],
    )

    assert result.status == "insufficient_evidence"


def test_invalid_evidence_id(monkeypatch):
    generator = make_generator()

    output = """
    {
        "claims": [
            {
                "text": "This claim has an invalid citation.",
                "evidence_ids": ["E99"]
            }
        ],
        "limitations": []
    }
    """

    monkeypatch.setattr(
        generator.client,
        "chat",
        lambda **kwargs: mock_response(output),
    )

    evidence = [
        {
            "source_type": "documents",
            "content": "Some relevant evidence.",
        }
    ]

    result = generator.generate("Test question", evidence)

    assert result.status == "error"
    assert "Unknown evidence IDs" in result.error


def test_claim_without_citation(monkeypatch):
    generator = make_generator()

    output = """
    {
        "claims": [
            {
                "text": "An unsupported factual claim.",
                "evidence_ids": []
            }
        ],
        "limitations": []
    }
    """

    monkeypatch.setattr(
        generator.client,
        "chat",
        lambda **kwargs: mock_response(output),
    )

    evidence = [
        {
            "source_type": "web",
            "content": "Relevant evidence.",
        }
    ]

    result = generator.generate("Test question", evidence)

    assert result.status == "error"
    assert "no supporting evidence ID" in result.error


def test_malformed_model_output(monkeypatch):
    generator = make_generator()

    monkeypatch.setattr(
        generator.client,
        "chat",
        lambda **kwargs: mock_response("not valid JSON"),
    )

    result = generator.generate(
        "Test question",
        [{"content": "Some evidence"}],
    )

    assert result.status == "error"

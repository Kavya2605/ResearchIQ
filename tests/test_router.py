
import pytest

from src.agents.router import SourceRouter


@pytest.fixture
def router():
    return SourceRouter(
        available_sources=["documents", "web", "database"]
    )


def test_document_routing(router):
    result = router.route("Explain RAG architecture", "documents")

    assert result.status == "ready"
    assert result.selected_sources == ["documents"]


def test_web_routing(router):
    result = router.route("Find recent RAG research", "web")

    assert result.status == "ready"
    assert result.selected_sources == ["web"]


def test_database_routing(router):
    result = router.route("Find transaction statistics", "database")

    assert result.status == "ready"
    assert result.selected_sources == ["database"]


def test_multiple_source_routing(router):
    result = router.route("Compare different RAG methods", "multiple")

    assert result.status == "ready"
    assert set(result.selected_sources) == {
        "documents", "web", "database"
    }


def test_unavailable_source():
    router = SourceRouter(available_sources=["documents"])

    result = router.route("Find recent information", "web")

    assert result.status == "unavailable"
    assert result.selected_sources == []


def test_empty_question(router):
    with pytest.raises(ValueError):
        router.route("", "documents")


def test_route_plan(router):
    plan = [
        {"question": "Explain RAG architecture", "source": "documents"},
        {"question": "Find recent RAG research", "source": "web"}
    ]

    results = router.route_plan(plan)

    assert len(results) == 2
    assert results[0].selected_sources == ["documents"]
    assert results[1].selected_sources == ["web"]

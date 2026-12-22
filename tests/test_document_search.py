
import pytest

from src.tools.document_search import DocumentSearchTool


class FakeChromaStore:
    def __init__(self, results=None):
        self.results = results or []
        self.last_query = None
        self.last_top_k = None

    def search(self, query, top_k=5):
        self.last_query = query
        self.last_top_k = top_k
        return self.results


@pytest.fixture
def sample_evidence():
    return [
        {
            "content": "RAG combines retrieval with generation.",
            "source_type": "documents",
            "source_id": "chunk_1",
            "source_name": "rag_notes.pdf",
            "page": 2,
            "url": None,
            "distance": 0.15,
            "metadata": {"source_name": "rag_notes.pdf", "page": 2},
        }
    ]


def test_document_search_success(sample_evidence):
    store = FakeChromaStore(sample_evidence)
    tool = DocumentSearchTool(store)

    result = tool.search("Explain RAG")

    assert result["status"] == "success"
    assert result["result_count"] == 1
    assert result["evidence"][0]["source_id"] == "chunk_1"


def test_document_search_no_results():
    tool = DocumentSearchTool(FakeChromaStore([]))

    result = tool.search("Unknown topic")

    assert result["status"] == "no_results"
    assert result["result_count"] == 0


def test_empty_question():
    tool = DocumentSearchTool(FakeChromaStore())

    with pytest.raises(ValueError):
        tool.search("")


def test_custom_top_k(sample_evidence):
    store = FakeChromaStore(sample_evidence)
    tool = DocumentSearchTool(store)

    tool.search("Explain RAG", top_k=3)

    assert store.last_top_k == 3


def test_query_is_forwarded(sample_evidence):
    store = FakeChromaStore(sample_evidence)
    tool = DocumentSearchTool(store)

    tool.search("Explain retrieval augmented generation")

    assert store.last_query == "Explain retrieval augmented generation"

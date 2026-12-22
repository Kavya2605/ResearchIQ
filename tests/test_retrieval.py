
import pytest

from src.agents.retrieval import MultiSourceRetriever


class FakeDocumentTool:
    def search(self, question):
        return {
            "status": "success",
            "evidence": [{
                "content": "RAG retrieves supporting documents.",
                "source_type": "documents",
                "source_id": "doc_1",
                "source_name": "rag.pdf",
                "metadata": {},
            }],
        }


class FakeWebTool:
    def search(self, question):
        return {
            "status": "success",
            "evidence": [{
                "content": "RAG combines retrieval and generation.",
                "source_type": "web",
                "source_id": "https://example.com/rag",
                "source_name": "RAG Guide",
                "url": "https://example.com/rag",
                "score": 0.9,
                "metadata": {},
            }],
        }


class FakeDatabaseTool:
    def search(self, query, params=()):
        return {
            "status": "success",
            "evidence": [{
                "content": '{"topic": "RAG"}',
                "source_type": "database",
                "source_id": "row_1",
                "source_name": "researchiq.db",
                "metadata": {},
            }],
        }


@pytest.fixture
def retriever():
    return MultiSourceRetriever(
        document_tool=FakeDocumentTool(),
        web_tool=FakeWebTool(),
        database_tool=FakeDatabaseTool(),
        database_query_builder=lambda question: (
            "SELECT * FROM research WHERE topic = ?",
            ("RAG",),
        ),
    )


def test_document_retrieval(retriever):
    result = retriever.retrieve([
        {"question": "Explain RAG architecture", "source": "documents"}
    ])

    assert result["status"] == "success"
    assert result["evidence_count"] == 1
    assert result["evidence"][0]["source_type"] == "documents"


def test_web_retrieval(retriever):
    result = retriever.retrieve([
        {"question": "Find RAG information", "source": "web"}
    ])

    assert result["evidence"][0]["source_type"] == "web"


def test_multiple_source_retrieval(retriever):
    result = retriever.retrieve([
        {"question": "Compare RAG methods", "source": "multiple"}
    ])

    assert result["evidence_count"] == 2
    assert {
        item["source_type"] for item in result["evidence"]
    } == {"documents", "web"}


def test_database_without_query_builder():
    retriever = MultiSourceRetriever(
        database_tool=FakeDatabaseTool()
    )

    result = retriever.retrieve([
        {"question": "Find RAG records", "source": "database"}
    ])

    assert result["status"] == "no_evidence"
    assert result["source_results"][0]["status"] == "unavailable"


def test_missing_document_tool():
    retriever = MultiSourceRetriever()

    result = retriever.retrieve([
        {"question": "Explain RAG architecture", "source": "documents"}
    ])

    assert result["status"] == "no_evidence"


def test_source_failure_does_not_stop_other_sources():
    class BrokenWebTool:
        def search(self, question):
            raise TimeoutError("Web timeout")

    retriever = MultiSourceRetriever(
        document_tool=FakeDocumentTool(),
        web_tool=BrokenWebTool(),
    )

    result = retriever.retrieve([
        {"question": "Explain RAG", "source": "multiple"}
    ])

    assert result["status"] == "success"
    assert result["evidence_count"] == 1
    assert any(
        item["status"] == "error"
        for item in result["source_results"]
    )


def test_empty_subquestion_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve([
            {"question": "", "source": "documents"}
        ])


def test_execution_trace_created(retriever):
    result = retriever.retrieve([
        {"question": "Explain RAG architecture", "source": "documents"}
    ])

    assert len(result["execution_trace"]) == 1
    assert result["execution_trace"][0]["node"] == "retrieval"


from app.service import get_retriever


def test_retriever_has_document_tool():
    retriever = get_retriever()

    assert retriever.document_tool is not None


def test_retriever_has_web_tool():
    retriever = get_retriever()

    assert retriever.web_tool is not None


def test_database_is_not_accidentally_enabled():
    retriever = get_retriever()

    assert retriever.database_tool is None


def test_retriever_has_expected_sources():
    retriever = get_retriever()

    assert retriever.router.available_sources == {
        "documents",
        "web",
    }

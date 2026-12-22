
from src.ingestion.text_chunker import chunk_text


def test_chunk_text_returns_chunks():
    text = "ResearchIQ " * 300

    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=150)

    assert len(chunks) > 1
    assert all(chunks)


def test_chunk_text_empty_input():
    assert chunk_text("") == []


def test_chunk_text_invalid_overlap():
    try:
        chunk_text("sample text", chunk_size=100, chunk_overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_chunk_text_preserves_content():
    text = "Artificial intelligence supports research."

    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text

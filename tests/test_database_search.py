
import sqlite3
import pytest

from src.tools.database_search import SQLiteSearchTool


@pytest.fixture
def database(tmp_path):
    db_path = tmp_path / "researchiq_test.db"

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE research (
            id INTEGER PRIMARY KEY,
            topic TEXT NOT NULL,
            category TEXT,
            score REAL
        )
    """)

    connection.executemany(
        """
        INSERT INTO research (topic, category, score)
        VALUES (?, ?, ?)
        """,
        [
            ("RAG", "GenAI", 0.95),
            ("Agentic RAG", "Agents", 0.91),
            ("Vector Search", "Retrieval", 0.88),
        ],
    )

    connection.commit()
    connection.close()

    return db_path


@pytest.fixture
def tool(database):
    return SQLiteSearchTool(database_path=str(database))


def test_database_search_success(tool):
    result = tool.search(
        "SELECT topic, score FROM research WHERE category = ?",
        ("GenAI",),
    )

    assert result["status"] == "success"
    assert result["result_count"] == 1
    assert result["evidence"][0]["source_type"] == "database"


def test_database_search_no_results(tool):
    result = tool.search(
        "SELECT * FROM research WHERE category = ?",
        ("Unknown",),
    )

    assert result["status"] == "no_results"
    assert result["result_count"] == 0


def test_empty_query(tool):
    with pytest.raises(ValueError):
        tool.search("")


def test_reject_insert(tool):
    with pytest.raises(ValueError):
        tool.search(
            "INSERT INTO research (topic) VALUES ('Unsafe')"
        )


def test_reject_multiple_statements(tool):
    with pytest.raises(ValueError):
        tool.search(
            "SELECT * FROM research; DROP TABLE research;"
        )


def test_parameterized_query(tool):
    result = tool.search(
        "SELECT * FROM research WHERE topic = ?",
        ("Agentic RAG",),
    )

    assert result["result_count"] == 1


def test_get_tables(tool):
    tables = tool.get_tables()

    assert "research" in tables


def test_get_schema(tool):
    schema = tool.get_schema()

    assert "research" in schema
    assert any(
        column["column"] == "topic"
        for column in schema["research"]
    )


def test_max_rows_limit(database):
    tool = SQLiteSearchTool(
        database_path=str(database),
        max_rows=2,
    )

    result = tool.search("SELECT * FROM research")

    assert result["result_count"] == 2
    assert result["truncated"] is True


def test_missing_database(tmp_path):
    tool = SQLiteSearchTool(
        database_path=str(tmp_path / "missing.db")
    )

    result = tool.search("SELECT * FROM research")

    assert result["status"] == "error"

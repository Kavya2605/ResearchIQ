
import json
import sqlite3
from pathlib import Path
from typing import Any
from contextlib import closing

class SQLiteSearchTool:
    def __init__(
        self,
        database_path: str = "data/researchiq.db",
        max_rows: int = 100,
    ):
        self.database_path = Path(database_path).resolve()
        self.max_rows = max_rows

        if self.max_rows < 1:
            raise ValueError("max_rows must be at least 1.")

    def _connect(self):
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.database_path}"
            )

        uri = self.database_path.as_uri() + "?mode=ro"

        return sqlite3.connect(
            uri,
            uri=True,
            timeout=5.0,
        )

    def get_tables(self) -> list[str]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()

        return [row[0] for row in rows]

    def get_schema(self) -> dict[str, list[dict[str, Any]]]:
        schema = {}

        with closing(self._connect()) as connection:
            for table in self.get_tables():
                # Table names originate from SQLite metadata.
                escaped_table = table.replace('"', '""')

                rows = connection.execute(
                    f'PRAGMA table_info("{escaped_table}")'
                ).fetchall()

                schema[table] = [
                    {
                        "column": row[1],
                        "type": row[2],
                        "not_null": bool(row[3]),
                        "primary_key": bool(row[5]),
                    }
                    for row in rows
                ]

        return schema

    def search(
        self,
        query: str,
        params: tuple = (),
    ) -> dict[str, Any]:

        if not query or not query.strip():
            raise ValueError("SQL query cannot be empty.")

        sql = query.strip()

        # Only a single read-only SELECT statement is accepted.
        if not sql.upper().startswith("SELECT "):
            raise ValueError("Only SELECT queries are permitted.")

        if ";" in sql.rstrip(";"):
            raise ValueError("Multiple SQL statements are not permitted.")

        try:
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row

                cursor = connection.execute(sql, params)

                if cursor.description is None:
                    raise ValueError("Query did not return rows.")

                columns = [item[0] for item in cursor.description]
                rows = cursor.fetchmany(self.max_rows + 1)

                truncated = len(rows) > self.max_rows
                rows = rows[:self.max_rows]

                records = [
                    dict(row) for row in rows
                ]

            evidence = []

            for index, record in enumerate(records):
                evidence.append({
                    "content": json.dumps(
                        record,
                        ensure_ascii=False,
                        default=str,
                    ),
                    "source_type": "database",
                    "source_id": f"sqlite_row_{index}",
                    "source_name": self.database_path.name,
                    "url": None,
                    "metadata": {
                        "columns": columns,
                    },
                })

            return {
                "query": sql,
                "source": "database",
                "status": "success" if evidence else "no_results",
                "result_count": len(evidence),
                "truncated": truncated,
                "columns": columns,
                "evidence": evidence,
                "error": None,
            }

        except (sqlite3.Error, FileNotFoundError) as exc:
            return {
                "query": sql,
                "source": "database",
                "status": "error",
                "result_count": 0,
                "truncated": False,
                "columns": [],
                "evidence": [],
                "error": str(exc),
            }

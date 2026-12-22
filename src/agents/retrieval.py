from typing import Any, Callable

from src.agents.evidence import EvidenceNormalizer
from src.agents.router import SourceRouter


class MultiSourceRetriever:
    def __init__(
        self,
        document_tool=None,
        web_tool=None,
        database_tool=None,
        database_query_builder: Callable | None = None,
        router: SourceRouter | None = None,
    ):
        self.document_tool = document_tool
        self.web_tool = web_tool
        self.database_tool = database_tool
        self.database_query_builder = database_query_builder
        # The v5.2 router defaults to documents + web. Database must be
        # explicitly enabled with SourceRouter(available_sources=[..., "database"]).
        self.router = router or SourceRouter()

    def _retrieve_source(self, source: str, question: str) -> dict[str, Any]:
        if source == "documents":
            if self.document_tool is None:
                return self._unavailable(source, "Document tool not configured.")
            return self.document_tool.search(question)

        if source == "web":
            if self.web_tool is None:
                return self._unavailable(source, "Web tool not configured.")
            return self.web_tool.search(question)

        if source == "database":
            if self.database_tool is None:
                return self._unavailable(source, "Database tool not configured.")
            if self.database_query_builder is None:
                return self._unavailable(
                    source, "No trusted database query builder configured."
                )
            sql, params = self.database_query_builder(question)
            if not sql:
                return self._unavailable(
                    source, "No safe database query could be constructed."
                )
            return self.database_tool.search(sql, params or ())

        return self._unavailable(source, "Unknown source.")

    @staticmethod
    def _unavailable(source: str, reason: str) -> dict[str, Any]:
        return {
            "source": source,
            "status": "unavailable",
            "result_count": 0,
            "evidence": [],
            "error": reason,
        }

    def retrieve(self, sub_questions: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(sub_questions, list):
            raise ValueError("sub_questions must be a list.")

        all_evidence = []
        source_results = []
        execution_trace = []
        question_evidence = []

        for item in sub_questions:
            question = str(item.get("question", "")).strip()
            original_question = str(item.get("original_question", question)).strip()
            requested_source = item.get("source")
            if not question:
                raise ValueError("A sub-question is empty.")

            current_evidence = []
            decision = self.router.route(
                question=question,
                requested_source=requested_source,
            )

            # Preserve an explicit unavailable result instead of silently
            # dropping a requested source filtered out by router policy.
            if decision.status == "unavailable":
                unavailable = self._unavailable(
                    str(requested_source or "unknown"), decision.reason
                )
                source_results.append({
                    "question": question,
                    "source": unavailable["source"],
                    "status": "unavailable",
                    "result_count": 0,
                    "error": unavailable["error"],
                })
                execution_trace.append({
                    "node": "retrieval",
                    "question": question,
                    "source": unavailable["source"],
                    "status": "unavailable",
                    "result_count": 0,
                    "error": unavailable["error"],
                })

            for source in decision.selected_sources:
                try:
                    result = self._retrieve_source(source, question)
                    evidence = EvidenceNormalizer.normalize_results(result)
                    current_evidence.extend(evidence)
                    all_evidence.extend(evidence)
                    source_results.append({
                        "question": question,
                        "source": source,
                        "status": result.get("status", "success"),
                        "result_count": len(evidence),
                        "error": result.get("error"),
                    })
                    execution_trace.append({
                        "node": "retrieval",
                        "question": question,
                        "source": source,
                        "status": result.get("status", "success"),
                        "result_count": len(evidence),
                    })
                except Exception as exc:
                    source_results.append({
                        "question": question,
                        "source": source,
                        "status": "error",
                        "result_count": 0,
                        "error": str(exc),
                    })
                    execution_trace.append({
                        "node": "retrieval",
                        "question": question,
                        "source": source,
                        "status": "error",
                        "error": str(exc),
                    })

            merged_question_evidence = EvidenceNormalizer.merge(
                [e.model_dump() for e in current_evidence]
            )
            question_evidence.append({
                "question": original_question,
                "retrieval_question": question,
                "evidence": [e.model_dump() for e in merged_question_evidence],
            })

        merged = EvidenceNormalizer.merge([e.model_dump() for e in all_evidence])
        successful = any(
            item.get("status") == "success" and item.get("result_count", 0) > 0
            for item in source_results
        )
        return {
            "evidence": [item.model_dump() for item in merged],
            "question_evidence": question_evidence,
            "source_results": source_results,
            "execution_trace": execution_trace,
            "status": "success" if successful else "no_evidence",
            "evidence_count": len(merged),
        }


import re
from typing import Any

from pydantic import BaseModel, Field


class RewriteResult(BaseModel):
    original_query: str
    rewritten_query: str
    retry_count: int = Field(ge=0)
    rewritten: bool
    reason: str


class QueryRewriter:
    def __init__(self, max_retries: int = 1):
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        self.max_retries = max_retries

    @staticmethod
    def _clean_terms(terms: list[str]) -> list[str]:
        cleaned = []
        seen = set()

        for term in terms:
            term = re.sub(r"\s+", " ", str(term)).strip()

            if not term:
                continue

            key = term.lower()

            if key not in seen:
                seen.add(key)
                cleaned.append(term)

        return cleaned

    def rewrite(
        self,
        question: str,
        missing_terms: list[str] | None = None,
        retry_count: int = 0,
    ) -> RewriteResult:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if retry_count < 0:
            raise ValueError("retry_count cannot be negative.")

        original = question.strip()

        if retry_count >= self.max_retries:
            return RewriteResult(
                original_query=original,
                rewritten_query=original,
                retry_count=retry_count,
                rewritten=False,
                reason="Maximum retry limit reached.",
            )

        terms = self._clean_terms(missing_terms or [])

        if not terms:
            return RewriteResult(
                original_query=original,
                rewritten_query=original,
                retry_count=retry_count,
                rewritten=False,
                reason="No missing terms available for rewriting.",
            )

        existing = original.lower()

        new_terms = [
            term for term in terms
            if term.lower() not in existing
        ]

        if not new_terms:
            return RewriteResult(
                original_query=original,
                rewritten_query=original,
                retry_count=retry_count,
                rewritten=False,
                reason="Missing terms are already present in the query.",
            )

        rewritten_query = (
            original + " " + " ".join(new_terms)
        )

        return RewriteResult(
            original_query=original,
            rewritten_query=rewritten_query,
            retry_count=retry_count + 1,
            rewritten=True,
            reason="Added missing evidence terms to improve retrieval.",
        )

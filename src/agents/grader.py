"""Keyword-based evidence screening with lightweight morphology normalization.

This grader is a retrieval-quality heuristic, not a semantic entailment model.
It preserves original surface terms in its report while comparing normalized
forms to reduce avoidable misses such as retrieval/retrieving/retrieved.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field


GradeStatus = Literal["sufficient", "weak", "insufficient"]

STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or",
    "of", "to", "in", "on", "for", "with", "by", "from", "what",
    "how", "why", "when", "where", "which", "who", "explain",
    "describe", "compare", "find", "show", "tell", "about", "does",
    "do", "can", "could", "should", "would", "this", "that", "these",
    "those", "it", "its", "their", "them", "using", "use", "used",
    "work", "works", "working", "role", "way", "ways",
}

# A small, deterministic normalizer. This is intentionally conservative and
# avoids external NLP/model dependencies.
_IRREGULAR_NORMALIZATION = {
    "retrieval": "retriev",
    "retrieve": "retriev",
    "retrieves": "retriev",
    "retrieved": "retriev",
    "retrieving": "retriev",
    "embedding": "embed",
    "embeddings": "embed",
    "indices": "index",
    "databases": "database",
    "forests": "forest",
    "trees": "tree",
    "networks": "network",
    "models": "model",
    "vectors": "vector",
    "documents": "document",
    "passages": "passage",
    "classifications": "classification",
    "predictions": "prediction",
}


def _normalize_token(token: str) -> str:
    token = token.lower()
    if token in _IRREGULAR_NORMALIZATION:
        return _IRREGULAR_NORMALIZATION[token]

    # Basic plural and inflection handling for common technical vocabulary.
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) > 2 and stem[-1:] == stem[-2:-1]:
            stem = stem[:-1]
        return stem
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


class EvidenceGrade(BaseModel):
    question: str
    status: GradeStatus
    relevance_score: float = Field(ge=0.0, le=1.0)
    evidence_count: int = Field(ge=0)
    matched_terms: list[str] = Field(default_factory=list)
    missing_terms: list[str] = Field(default_factory=list)
    reason: str
    needs_retry: bool


class EvidenceGrader:
    def __init__(
        self,
        sufficient_threshold: float = 0.50,
        weak_threshold: float = 0.20,
    ):
        if not 0 <= weak_threshold < sufficient_threshold <= 1:
            raise ValueError("Invalid grading thresholds.")
        self.sufficient_threshold = sufficient_threshold
        self.weak_threshold = weak_threshold

    @staticmethod
    def tokenize(text: str) -> set[str]:
        """Return normalized, non-stopword terms for matching."""
        words = re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())
        return {
            _normalize_token(word)
            for word in words
            if len(word) > 1 and word not in STOP_WORDS
        }

    @staticmethod
    def _surface_terms(text: str) -> dict[str, str]:
        """Map normalized terms to a readable original token for reports."""
        words = re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())
        result = {}
        for word in words:
            if len(word) > 1 and word not in STOP_WORDS:
                result.setdefault(_normalize_token(word), word)
        return result

    def grade(
        self,
        question: str,
        evidence: list[dict[str, Any]],
    ) -> EvidenceGrade:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        if not isinstance(evidence, list):
            raise ValueError("Evidence must be a list.")

        question_surface = self._surface_terms(question)
        question_terms = set(question_surface)
        if not question_terms:
            return EvidenceGrade(
                question=question,
                status="insufficient",
                relevance_score=0.0,
                evidence_count=0,
                reason="Question contains no meaningful search terms.",
                needs_retry=True,
            )

        evidence_terms: set[str] = set()
        valid_evidence_count = 0
        best_item_score = 0.0
        for item in evidence:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", ""))
            title = str(item.get("title", ""))
            item_terms = self.tokenize(f"{content} {title}")
            if not item_terms:
                continue
            valid_evidence_count += 1
            evidence_terms.update(item_terms)
            # A large collection of unrelated chunks must not become
            # "sufficient" merely by scattering query terms across them.
            item_score = len(question_terms & item_terms) / len(question_terms)
            best_item_score = max(best_item_score, item_score)

        matched_normalized = question_terms & evidence_terms
        missing_normalized = question_terms - evidence_terms
        score = len(matched_normalized) / len(question_terms)

        if valid_evidence_count == 0 or score < self.weak_threshold:
            status = "insufficient"
            reason = "Retrieved evidence has insufficient normalized term coverage."
        elif best_item_score < self.sufficient_threshold:
            status = "weak"
            reason = (
                "Question terms are scattered across evidence, but no individual "
                "evidence item reaches the sufficient normalized-overlap threshold."
            )
        elif score < self.sufficient_threshold:
            status = "weak"
            reason = "Some relevant terms were found, but normalized term coverage is limited."
        else:
            status = "sufficient"
            reason = (
                "Retrieved evidence has reasonable normalized term coverage "
                "and at least one individually relevant evidence item."
            )

        matched = sorted(question_surface[token] for token in matched_normalized)
        missing = sorted(question_surface[token] for token in missing_normalized)
        return EvidenceGrade(
            question=question,
            status=status,
            relevance_score=round(score, 3),
            evidence_count=valid_evidence_count,
            matched_terms=matched,
            missing_terms=missing,
            reason=reason,
            needs_retry=status != "sufficient",
        )

    def grade_plan(
        self,
        sub_questions: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
    ) -> list[EvidenceGrade]:
        """Grade each sub-question independently against the supplied evidence."""
        return [self.grade(item["question"], evidence) for item in sub_questions]

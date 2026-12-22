import re
from typing import Any


class CompletenessEvaluator:
    """Heuristic coverage check against the planner's sub-questions.

    This is a screening step, not semantic entailment or proof of correctness.
    """

    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "can", "could", "did", "do", "does", "for", "from", "give", "how",
        "in", "into", "is", "it", "its", "of", "on", "or", "please", "the",
        "their", "this", "to", "was", "what", "when", "where", "which",
        "who", "why", "with", "work", "explain", "describe", "discuss",
        "role", "main", "key", "important", "following", "introduced",
        "component", "components", "architecture", "transformer", "mechanism",
        # Output-format terms are not research concepts.
        "sentence", "sentences", "word", "words", "bullet", "bullets",
        "point", "points", "paragraph", "paragraphs", "briefly", "brief",
        "short", "concise", "detail", "format", "list",
        "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten",
    }

    FORMAT_PATTERNS = (
        r"\b(?:in\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:sentences?|words?|paragraphs?|bullet\s+points?)\b",
        r"\b(?:briefly|in\s+brief|in\s+short|concisely)\b",
    )

    def __init__(self, minimum_coverage: float = 0.75):
        if not 0 <= minimum_coverage <= 1:
            raise ValueError("minimum_coverage must be between 0 and 1")
        self.minimum_coverage = minimum_coverage

    @staticmethod
    def _normalize_term(token: str) -> str:
        aliases = {
            "databases": "database",
            "retrieval": "retrieve",
            "retrieving": "retrieve",
            "retrieved": "retrieve",
            "embeddings": "embedding",
            "vectors": "vector",
            "documents": "document",
        }
        if token in aliases:
            return aliases[token]
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        cleaned = str(text).lower()
        for pattern in cls.FORMAT_PATTERNS:
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
        return {
            cls._normalize_term(token)
            for token in re.findall(r"[a-zA-Z0-9]+", cleaned)
            if len(token) > 2 and token not in cls.STOPWORDS and not token.isdigit()
        }

    @staticmethod
    def _value(item: Any, key: str, default=None):
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    def evaluate(self, sub_questions: list, claims: list) -> dict:
        answer_text = " ".join(
            str(self._value(claim, "text", "")) for claim in (claims or [])
        )
        answer_terms = self._terms(answer_text)

        checks = []
        for item in sub_questions or []:
            question = (
                self._value(item, "question")
                or self._value(item, "text")
                or str(item)
            )
            required = self._terms(question)
            matched = sorted(required.intersection(answer_terms))
            missing = sorted(required.difference(answer_terms))
            coverage = round(len(matched) / len(required), 3) if required else 1.0
            covered = not required or coverage >= self.minimum_coverage

            checks.append({
                "sub_question": str(question),
                "status": "covered" if covered else "missing_coverage",
                "coverage": coverage,
                "matched_terms": matched,
                "missing_terms": missing,
            })

        if not checks:
            return {
                "status": "not_assessed",
                "complete": False,
                "checks": [],
                "summary": "No planner sub-questions were available for completeness assessment.",
                "limitations": [
                    "Completeness could not be assessed because the planner supplied no sub-questions."
                ],
            }

        missing_count = sum(check["status"] != "covered" for check in checks)
        complete = missing_count == 0
        return {
            "status": "complete" if complete else "incomplete",
            "complete": complete,
            "checks": checks,
            "summary": (
                "All planned sub-questions have sufficient keyword coverage."
                if complete else
                f"{missing_count} of {len(checks)} planned sub-question(s) have incomplete keyword coverage."
            ),
            "limitations": [
                "This is a lexical coverage heuristic; it does not establish semantic completeness or factual correctness."
            ],
        }

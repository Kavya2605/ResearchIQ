
import re
from typing import Literal

from pydantic import BaseModel, Field


class CitationReference(BaseModel):
    evidence_id: str
    source_type: str
    source_name: str = ""
    title: str = ""
    url: str | None = None
    page: int | str | None = None


class ClaimValidation(BaseModel):
    claim: str
    status: Literal["valid", "invalid", "needs_review"]
    cited_evidence: list[CitationReference] = Field(default_factory=list)
    unknown_evidence_ids: list[str] = Field(default_factory=list)
    support_overlap: float = 0.0
    support_status: Literal[
        "likely_supported",
        "needs_review",
        "not_assessed",
    ] = "not_assessed"
    issues: list[str] = Field(default_factory=list)


class CitationValidationResult(BaseModel):
    status: Literal["success", "needs_review", "invalid"]
    total_claims: int
    valid_claims: int
    invalid_claims: int
    claims_needing_review: int
    results: list[ClaimValidation] = Field(default_factory=list)
    summary: list[str] = Field(default_factory=list)


class CitationValidator:
    """
    Validates citation IDs and source traceability.

    The lexical overlap score is a screening heuristic only.
    It does not establish semantic entailment.
    """

    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "in", "on",
        "for", "and", "or", "but", "with", "by", "from",
        "as", "at", "this", "that", "these", "those",
        "it", "its", "they", "their", "we", "you",
        "can", "could", "may", "might", "will", "would",
        "should", "do", "does", "did", "has", "have",
        "had", "which", "what", "how", "when", "where",
        "who", "why", "into", "about", "based", "using",
    }

    def __init__(self, min_overlap: float = 0.20):
        if not 0 <= min_overlap <= 1:
            raise ValueError("min_overlap must be between 0 and 1")

        self.min_overlap = min_overlap

    @staticmethod
    def _get_value(item, key, default=None):
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {
            word for word in words
            if len(word) > 1 and word not in cls.STOPWORDS
        }

    @classmethod
    def _clean_claim(cls, text: str) -> str:
        return re.sub(r"\[E\d+\]", "", text).strip()

    def _overlap_score(
        self,
        claim_text: str,
        evidence_items: list[dict],
    ) -> float:
        claim_tokens = self._tokens(claim_text)

        if not claim_tokens:
            return 0.0

        evidence_text = " ".join(
            " ".join(
                str(item.get(field) or "")
                for field in ("title", "content")
            )
            for item in evidence_items
        )

        evidence_tokens = self._tokens(evidence_text)

        if not evidence_tokens:
            return 0.0

        overlap = claim_tokens.intersection(evidence_tokens)
        return round(len(overlap) / len(claim_tokens), 3)

    @staticmethod
    def _has_source_reference(item: dict) -> bool:
        source_type = str(item.get("source_type", "")).lower()

        if source_type == "web":
            return bool(item.get("url"))

        if source_type == "documents":
            return bool(
                item.get("source_name")
                or item.get("source_id")
                or item.get("title")
            )

        if source_type == "database":
            return bool(
                item.get("source_name")
                or item.get("source_id")
            )

        return bool(
            item.get("source_name")
            or item.get("source_id")
            or item.get("url")
        )

    def validate(
        self,
        claims: list,
        evidence: list[dict],
    ) -> CitationValidationResult:

        evidence_map = {}

        for index, item in enumerate(evidence, start=1):
            evidence_id = item.get("evidence_id", f"E{index}")
            evidence_map[str(evidence_id)] = item

        results = []

        for claim in claims:
            claim_text = str(
                self._get_value(claim, "text", "")
            ).strip()

            claim_text = self._clean_claim(claim_text)

            evidence_ids = self._get_value(
                claim, "evidence_ids", []
            ) or []

            evidence_ids = list(dict.fromkeys(
                str(item) for item in evidence_ids
            ))

            issues = []
            cited_items = []
            references = []
            unknown_ids = []

            if not claim_text:
                issues.append("Claim text is empty.")

            if not evidence_ids:
                issues.append("Claim has no citation.")

            for evidence_id in evidence_ids:
                item = evidence_map.get(evidence_id)

                if item is None:
                    unknown_ids.append(evidence_id)
                    issues.append(
                        f"Unknown evidence ID: {evidence_id}"
                    )
                    continue

                cited_items.append(item)

                source_type = str(
                    item.get("source_type", "unknown")
                )

                source_name = str(
                    item.get("source_name") or ""
                )

                title = str(item.get("title") or "")

                url = item.get("url")
                page = item.get("page")

                references.append(
                    CitationReference(
                        evidence_id=evidence_id,
                        source_type=source_type,
                        source_name=source_name,
                        title=title,
                        url=url,
                        page=page,
                    )
                )

                if not self._has_source_reference(item):
                    issues.append(
                        f"{evidence_id} has incomplete source metadata."
                    )

            overlap = self._overlap_score(
                claim_text,
                cited_items,
            )

            if not cited_items:
                support_status = "not_assessed"
            elif overlap >= self.min_overlap:
                support_status = "likely_supported"
            else:
                support_status = "needs_review"

            if support_status == "needs_review":
                issues.append(
                    "Low lexical overlap; manual support review required."
                )

            if unknown_ids or not evidence_ids or not claim_text:
                status = "invalid"
            elif any(
                "incomplete source metadata" in issue
                for issue in issues
            ) or support_status == "needs_review":
                status = "needs_review"
            else:
                status = "valid"

            results.append(
                ClaimValidation(
                    claim=claim_text,
                    status=status,
                    cited_evidence=references,
                    unknown_evidence_ids=unknown_ids,
                    support_overlap=overlap,
                    support_status=support_status,
                    issues=issues,
                )
            )

        valid_count = sum(
            item.status == "valid" for item in results
        )

        invalid_count = sum(
            item.status == "invalid" for item in results
        )

        review_count = sum(
            item.status == "needs_review" for item in results
        )

        if invalid_count:
            overall_status = "invalid"
        elif review_count:
            overall_status = "needs_review"
        else:
            overall_status = "success"

        summary = []

        if invalid_count:
            summary.append(
                "One or more claims contain missing or invalid citations."
            )

        if review_count:
            summary.append(
                "One or more claims require source or support review."
            )

        if not invalid_count and not review_count:
            summary.append(
                "All claims passed structural citation checks and "
                "the lexical screening threshold."
            )

        return CitationValidationResult(
            status=overall_status,
            total_claims=len(results),
            valid_claims=valid_count,
            invalid_claims=invalid_count,
            claims_needing_review=review_count,
            results=results,
            summary=summary,
        )

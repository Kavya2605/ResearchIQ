
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


SourceType = Literal["documents", "web", "database"]


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str = Field(min_length=1)
    source_type: SourceType
    source_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)

    title: str | None = None
    url: str | None = None
    page: int | None = None

    # Keep these separate: they have different meanings.
    relevance_score: float | None = None
    distance: float | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content", "source_id", "source_name")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Field cannot be empty.")
        return value


class EvidenceNormalizer:

    @staticmethod
    def normalize_item(raw: dict[str, Any]) -> EvidenceItem:
        if not isinstance(raw, dict):
            raise ValueError("Evidence record must be a dictionary.")

        data = dict(raw)

        # Tavily uses "score"; normalize it to relevance_score.
        if "score" in data and "relevance_score" not in data:
            data["relevance_score"] = data.pop("score")

        # Preserve ChromaDB distance separately.
        return EvidenceItem.model_validate(data)

    @classmethod
    def normalize_results(
        cls,
        tool_result: dict[str, Any] | list[dict[str, Any]],
    ) -> list[EvidenceItem]:

        if isinstance(tool_result, list):
            raw_items = tool_result

        elif isinstance(tool_result, dict):
            status = tool_result.get("status")

            if status in {"error", "unavailable"}:
                return []

            raw_items = tool_result.get("evidence", [])

        else:
            raise ValueError("Unsupported retrieval result format.")

        if not isinstance(raw_items, list):
            raise ValueError("Evidence must be provided as a list.")

        normalized = []
        seen = set()

        for raw in raw_items:
            item = cls.normalize_item(raw)

            # Avoid duplicate records from the same source.
            identity = (item.source_type, item.source_id)

            if identity in seen:
                continue

            seen.add(identity)
            normalized.append(item)

        return normalized

    @classmethod
    def merge(
        cls,
        *tool_results: dict[str, Any] | list[dict[str, Any]],
    ) -> list[EvidenceItem]:

        merged = []
        seen = set()

        for result in tool_results:
            items = cls.normalize_results(result)

            for item in items:
                identity = (item.source_type, item.source_id)

                if identity not in seen:
                    seen.add(identity)
                    merged.append(item)

        return merged

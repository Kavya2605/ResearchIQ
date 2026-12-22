
from typing import Any, Literal

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(
        min_length=5,
        max_length=1000,
        description="Research question to investigate",
    )


class ResearchAccepted(BaseModel):
    task_id: str
    status: Literal["queued"] = "queued"
    message: str = "Research task accepted."


class ResearchTaskResponse(BaseModel):
    task_id: str
    status: Literal[
        "queued",
        "running",
        "completed",
        "needs_review",
        "insufficient_evidence",
        "citation_invalid",
        "failed",
    ]
    question: str
    result: dict[str, Any] | None = None
    error: str | None = None

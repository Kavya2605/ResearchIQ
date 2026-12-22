
from typing import Literal
from pydantic import BaseModel, Field

SourceType = Literal["documents", "web", "database", "multiple"]


class RoutingDecision(BaseModel):
    question: str
    requested_source: SourceType
    selected_sources: list[str] = Field(default_factory=list)
    status: Literal["ready", "unavailable"]
    reason: str


class SourceRouter:
    def __init__(
        self,
        available_sources: list[str] | None = None
    ):
        # Database is not assumed to exist. Enable it only when the caller
        # explicitly supplies it after configuring a trusted query tool.
        configured = ["documents", "web"] if available_sources is None else available_sources
        allowed = {"documents", "web", "database"}
        self.available_sources = set(configured) & allowed

    def route(
        self,
        question: str,
        requested_source: SourceType
    ) -> RoutingDecision:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if requested_source == "multiple":
            # Never fan out to a source that is not configured.
            selected = sorted(self.available_sources)
        else:
            selected = (
                [requested_source]
                if requested_source in self.available_sources
                else []
            )

        if not selected:
            return RoutingDecision(
                question=question,
                requested_source=requested_source,
                selected_sources=[],
                status="unavailable",
                reason=f"Requested source '{requested_source}' is unavailable."
            )

        return RoutingDecision(
            question=question,
            requested_source=requested_source,
            selected_sources=selected,
            status="ready",
            reason="Source selection completed successfully."
        )

    def route_plan(
        self,
        sub_questions: list[dict]
    ) -> list[RoutingDecision]:

        decisions = []

        for item in sub_questions:
            decision = self.route(
                question=item["question"],
                requested_source=item["source"]
            )
            decisions.append(decision)

        return decisions

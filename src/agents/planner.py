
import os
import time
from typing import Literal

import ollama
from pydantic import BaseModel, Field, ValidationError


# -------------------------------
# Configuration
# -------------------------------

MODEL_NAME = "llama3.2:1b"

PLANNER_TIMEOUT = float(
    os.getenv("PLANNER_TIMEOUT", "40")
)

MAX_SUB_QUESTIONS = 3


# -------------------------------
# Pydantic schemas
# -------------------------------

class SubQuestion(BaseModel):
    question: str = Field(
        min_length=10,
        max_length=500
    )

    source: Literal[
        "documents",
        "web",
        "database",
        "multiple"
    ]

    reason: str = Field(
        min_length=5,
        max_length=500
    )


class ResearchPlan(BaseModel):
    sub_questions: list[SubQuestion] = Field(
        min_length=1,
        max_length=MAX_SUB_QUESTIONS
    )


# -------------------------------
# Planner prompt
# -------------------------------

PLANNER_PROMPT = """
You are an expert research planning agent.

Create the smallest plan that fully covers the user's request. You may create
at most three sub-questions. A simple request should remain one sub-question.

Planning requirements:
- Stay strictly faithful to the user's wording and intent. A sub-question may clarify
  or split a requested task, but must not add new entities, experimental conditions,
  crops, features, metrics, methods, or assumptions that the user did not request.
- Do not turn a broad request into a request for extra details (for example, do not
  introduce fertilizer, planting density, satellite imagery, or specific crops unless
  the user explicitly mentions them).
- Preserve the exact scope of named documents. If the user names a document as a
  source for validation guidance, do not assume it contains results for the experiment.
- Use sub-questions to retrieve only the facts needed to answer the original request.
- Identify every distinct fact, comparison, metric, or decision requested.
- If the request has multiple parts, make sure every part appears in at least
  one sub-question. Do not silently drop the second or later part.
- Keep different requested metrics or entities explicit; do not replace a
  requested value with a related metric.
- Make each sub-question independently searchable and answerable.
- For a comparison, preserve both sides and the comparison criterion.
- Do not create generic sub-questions such as "research the topic".
- Do not invent facts or assume that a source contains an answer.

Source selection:
- Use only sources listed as AVAILABLE in the user message.
- Use documents for facts that should come from uploaded documents.
- Use web for current information or external research.
- Use database only when it is listed as available and the question needs
  structured records or numerical queries.
- Use multiple only when one sub-question genuinely needs more than one
  available source. Otherwise choose the single best source.

Return only structured output matching the supplied schema. Keep the plan
within the maximum number of sub-questions.
"""


# -------------------------------
# Planner implementation
# -------------------------------

class ResearchPlanner:

    def __init__(self, available_sources: list[str] | None = None):
        # The application currently enables document and web retrieval by
        # default. Database must be opted in explicitly when its query tool is
        # configured; do not tell the model an unavailable source exists.
        self.available_sources = sorted(set(
            available_sources if available_sources is not None
            else ["documents", "web"]
        ) & {"documents", "web", "database"})
        if not self.available_sources:
            raise ValueError("At least one research source must be available.")
        self.client = ollama.Client(
            timeout=PLANNER_TIMEOUT
        )

    def create_plan(
        self,
        question: str
    ) -> tuple[ResearchPlan, float]:

        if not question or not question.strip():
            raise ValueError(
                "Research question cannot be empty."
            )

        start_time = time.perf_counter()

        try:

            response = self.client.chat(
                model=MODEL_NAME,

                messages=[
                    {
                        "role": "system",
                        "content": PLANNER_PROMPT
                    },
                    {
                        "role": "user",
                        "content": (
                            "AVAILABLE SOURCES: " + ", ".join(self.available_sources)
                            + "\n\nUSER QUESTION: " + question.strip()
                        )
                    }
                ],

                # Ollama structured output
                format=ResearchPlan.model_json_schema(),

                options={
                    "temperature": 0,
                    "num_predict": 256,
                    "num_ctx": 2048
                },

                # Keep the model loaded
                keep_alive="10m"
            )

            raw_output = (
                response["message"]["content"]
            )

            # Validate structured response
            plan = ResearchPlan.model_validate_json(
                raw_output
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            return plan, round(elapsed, 3)

        except ValidationError as exc:

            raise RuntimeError(
                f"Planner returned invalid structured output: {exc}"
            ) from exc

        except Exception as exc:

            raise RuntimeError(
                f"Planner execution failed: {exc}"
            ) from exc


# -------------------------------
# Convenience function
# -------------------------------

def generate_research_plan(
    question: str
) -> dict:

    planner = ResearchPlanner()

    plan, elapsed = planner.create_plan(
        question
    )

    return {
        "original_question": question,
        "sub_questions": [
            item.model_dump()
            for item in plan.sub_questions
        ],
        "execution_time": elapsed,
        "model": MODEL_NAME,
        "status": "success"
    }

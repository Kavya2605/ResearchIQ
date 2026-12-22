from typing import TypedDict, Any


class AgentState(TypedDict, total=False):
    # User input
    question: str
    current_question: str

    # Planner output
    plan: dict[str, Any]
    sub_questions: list[dict[str, Any]]

    # Retrieval data
    evidence: list[dict[str, Any]]
    question_evidence: list[dict[str, Any]]
    retrieval_results: list[dict[str, Any]]
    source_results: list[dict[str, Any]]

    # Evidence grading and retry management
    evidence_grade: dict[str, Any]
    grade_history: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    rewrite_result: dict[str, Any]
    rewritten_queries: list[str]
    retry_sub_questions: list[dict[str, Any]]

    # Answer generation and citation validation
    answer: str
    answer_claims: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    citation_validation: dict[str, Any]

    # Execution and resource tracking
    execution_trace: list[dict[str, Any]]
    start_time: float
    deadline: float
    token_usage: int
    estimated_cost: float

    # Workflow status
    status: str
    error: str | None

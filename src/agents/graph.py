import time
from langgraph.graph import StateGraph, START, END

from src.agents.state import AgentState
from src.agents.planner import ResearchPlanner
from src.agents.retrieval import MultiSourceRetriever
from src.agents.grader import EvidenceGrader
from src.agents.rewriter import QueryRewriter
from src.agents.evidence import EvidenceNormalizer
from src.agents.answer_generator import AnswerGenerator
from src.agents.citation_validator import CitationValidator
from src.agents.completeness_evaluator import CompletenessEvaluator

planner = ResearchPlanner()
retriever = MultiSourceRetriever()
grader = EvidenceGrader()
rewriter = QueryRewriter(max_retries=1)
answer_generator = AnswerGenerator(
    model="llama3.2:1b",
    timeout=45,
    max_evidence=2,
    max_content_chars=500,
    validation_retries=1,
)
citation_validator = CitationValidator()
completeness_evaluator = CompletenessEvaluator()


def _dump(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return vars(value)
    return value


def _round_robin_evidence(question_evidence, max_items=None):
    """Interleave evidence groups so selected chunks cover distinct sub-questions.

    This is the lightweight v5 selection strategy: preserve retrieval order
    within each question group, deduplicate chunks, and stop at the generator's
    configured evidence limit. It intentionally performs no lexical filtering.
    """
    groups = []
    for group in question_evidence or []:
        items = group.get("evidence", []) or []
        groups.append([_dump(item) for item in items])

    ordered = []
    seen = set()
    max_length = max((len(group) for group in groups), default=0)
    for index in range(max_length):
        for group in groups:
            if index >= len(group):
                continue
            item = group[index]
            identity = (
                item.get("source_type"),
                item.get("source_id") or item.get("url"),
                item.get("page"),
                item.get("content", "")[:180],
            )
            if identity in seen:
                continue
            seen.add(identity)
            ordered.append(item)
            if max_items is not None and len(ordered) >= max_items:
                return ordered
    return ordered


def select_relevant_evidence(question, question_evidence, max_items=2):
    """Prioritize evidence with meaningful keyword overlap."""
    question_terms = {
        token.lower()
        for token in question.split()
        if len(token) > 2
    }

    candidates = []

    for group in question_evidence or []:
        for raw_item in group.get("evidence", []):
            item = _dump(raw_item)
            content = str(item.get("content", "")).lower()
            title = str(item.get("title", "")).lower()

            text = f"{title} {content}"

            score = sum(
                term in text for term in question_terms
            )

            if score > 0:
                candidates.append((score, item))

    candidates.sort(key=lambda x: x[0], reverse=True)

    selected = []
    seen = set()

    for score, item in candidates:
        identity = (
            item.get("source_name"),
            item.get("url"),
            item.get("page"),
            item.get("content", "")[:180],
        )

        if identity in seen:
            continue

        seen.add(identity)
        selected.append(item)

        if len(selected) >= max_items:
            break

    return selected

def route_after_planner(state):
    return "end" if state.get("status") == "failed" else "retrieve"


def route_after_retrieval(state):
    return "end" if state.get("status") == "failed" else "grade"


def route_after_grading(state):
    """Retry weak sub-questions, but permit a clearly partial answer at the end.

    Partial generation requires at least one independently sufficient
    sub-question. If every sub-question is weak/insufficient, the graph stops
    rather than generating from globally weak evidence.
    """
    if state.get("status") == "failed":
        return "end"

    grade = state.get("evidence_grade", {})
    if grade.get("all_sufficient"):
        return "generate"

    retries_exhausted = state.get("retry_count", 0) >= state.get("max_retries", 1)
    if retries_exhausted and grade.get("partial_supported"):
        return "generate_partial"
    if retries_exhausted:
        return "end"
    return "rewrite"


def route_after_rewrite(state):
    if state.get("retry_sub_questions"):
        return "retrieve"
    # If no rewrite could be produced, preserve any already-supported portion.
    if state.get("evidence_grade", {}).get("partial_supported"):
        return "generate_partial"
    return "end"


def route_after_generation(state):
    return "evaluate" if state.get("status") in {
        "answer_generated", "answer_needs_review"
    } else "end"


def route_after_completeness(state):
    return "validate"


def build_graph(custom_planner=None, custom_retriever=None, custom_grader=None,
                custom_rewriter=None, custom_answer_generator=None,
                custom_citation_validator=None, custom_completeness_evaluator=None):
    p = custom_planner or planner
    r = custom_retriever or retriever
    g = custom_grader or grader
    rw = custom_rewriter or rewriter
    ag = custom_answer_generator or answer_generator
    cv = custom_citation_validator or citation_validator
    ce = custom_completeness_evaluator or completeness_evaluator
    max_evidence = getattr(ag, "max_evidence", 4)
    if not isinstance(max_evidence, int) or max_evidence <= 0:
        max_evidence = 4

    def planner_node(state):
        start = time.perf_counter()
        try:
            plan, model_time = p.create_plan(state["question"])
            subs = [item.model_dump() for item in plan.sub_questions]
            return {
                "plan": plan.model_dump(), "sub_questions": subs,
                "current_question": state["question"], "status": "planning_completed",
                "error": None,
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "planner", "status": "success",
                    "execution_time": round(time.perf_counter()-start, 3),
                    "model_time": model_time, "sub_question_count": len(subs)}],
            }
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "execution_trace": state.get("execution_trace", []) + [{
                        "node": "planner", "status": "failed", "error": str(exc)}]}

    def retrieval_node(state):
        start = time.perf_counter()
        try:
            questions = (
                state.get("retry_sub_questions", [])
                if state.get("retry_count", 0)
                else state.get("sub_questions", [])
            )
            result = r.retrieve(questions)
            evidence_by_question = {
                x["question"]: x.get("evidence", [])
                for x in state.get("question_evidence", [])
            }
            retrieval_q_by_question = {
                x["question"]: x.get("retrieval_question", x["question"])
                for x in state.get("question_evidence", [])
            }
            for item in result.get("question_evidence", []):
                key = item["question"]
                evidence_by_question[key] = EvidenceNormalizer.merge(
                    evidence_by_question.get(key, []) + item.get("evidence", [])
                )
                retrieval_q_by_question[key] = item.get("retrieval_question", key)

            q_evidence = [{
                "question": key,
                "retrieval_question": retrieval_q_by_question.get(key, key),
                "evidence": [_dump(x) for x in value],
            } for key, value in evidence_by_question.items()]

            all_items = [x for group in q_evidence for x in group["evidence"]]
            merged = EvidenceNormalizer.merge(all_items)
            return {
                "evidence": [_dump(x) for x in merged],
                "question_evidence": q_evidence,
                "source_results": state.get("source_results", []) + result.get("source_results", []),
                "retrieval_results": state.get("retrieval_results", []) + [result],
                "execution_trace": state.get("execution_trace", []) + result.get("execution_trace", []) + [{
                    "node": "retrieval", "status": result.get("status", "unknown"),
                    "execution_time": round(time.perf_counter()-start, 3),
                    "evidence_count": result.get("evidence_count", len(merged)),
                    "retry_count": state.get("retry_count", 0)}],
                "status": "retrieval_completed", "error": None,
            }
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "execution_trace": state.get("execution_trace", []) + [{
                        "node": "retrieval", "status": "failed", "error": str(exc)}]}

    def grading_node(state):
        try:
            grades = [
                _dump(g.grade(question=item["question"], evidence=item.get("evidence", [])))
                for item in state.get("question_evidence", [])
            ]
            sufficient_count = sum(
                x.get("status") == "sufficient" and x.get("evidence_count", 0) > 0
                for x in grades
            )
            all_sufficient = bool(grades) and sufficient_count == len(grades)
            partial_supported = 0 < sufficient_count < len(grades)
            weak_count = sum(x.get("status") == "weak" for x in grades)
            insufficient_count = sum(x.get("status") == "insufficient" for x in grades)
            grade_summary = {
                "grades": grades,
                "all_sufficient": all_sufficient,
                "partial_supported": partial_supported,
                "sufficient_count": sufficient_count,
                "weak_count": weak_count,
                "insufficient_count": insufficient_count,
                "total_sub_questions": len(grades),
            }
            return {
                "evidence_grade": grade_summary,
                "grade_history": state.get("grade_history", []) + grades,
                "status": (
                    "evidence_sufficient" if all_sufficient
                    else "evidence_partial" if partial_supported
                    else "evidence_insufficient"
                ),
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "grader", "status": "success", "grade_count": len(grades),
                    "sufficient_count": sufficient_count,
                    "weak_count": weak_count,
                    "insufficient_count": insufficient_count,
                    "partial_supported": partial_supported,
                    "retry_count": state.get("retry_count", 0)}],
            }
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "execution_trace": state.get("execution_trace", []) + [{
                        "node": "grader", "status": "failed", "error": str(exc)}]}

    def rewrite_node(state):
        retry_items, rewritten, records = [], list(state.get("rewritten_queries", [])), []
        original_map = {
            x.get("original_question", x["question"]): x
            for x in state.get("sub_questions", [])
        }
        for grade_item in state.get("evidence_grade", {}).get("grades", []):
            if not grade_item.get("needs_retry"):
                continue
            original = grade_item["question"]
            original_item = original_map.get(original)
            if original_item is None:
                continue
            result = rw.rewrite(
                question=original,
                missing_terms=grade_item.get("missing_terms", []),
                retry_count=state.get("retry_count", 0),
            )
            records.append(_dump(result))
            if result.rewritten:
                retry_items.append({
                    **original_item, "original_question": original,
                    "question": result.rewritten_query,
                })
                rewritten.append(result.rewritten_query)
        return {
            "retry_sub_questions": retry_items, "rewritten_queries": rewritten,
            "rewrite_result": {"results": records, "rewritten_count": len(retry_items)},
            "retry_count": state.get("retry_count", 0) + (1 if retry_items else 0),
            "status": "retrying" if retry_items else "insufficient_evidence",
            "execution_trace": state.get("execution_trace", []) + [{
                "node": "rewriter", "status": "success" if retry_items else "no_rewrite",
                "rewritten_count": len(retry_items)}],
        }

    
    def generate_node(state):
        start = time.perf_counter()
        evidence = select_relevant_evidence(
             state["question"],
             state.get("question_evidence", []),
             max_items=max_evidence,
             )

        # DEBUG: Inspect the evidence selected for answer generation.
        print("\n========== SELECTED EVIDENCE DEBUG ==========")
        print("RESEARCH QUESTION:", state.get("question"))
        print("SELECTED EVIDENCE COUNT:", len(evidence))
        for index, item in enumerate(evidence, start=1):
            print(f"\n--- EVIDENCE {index} ---")
            print("SOURCE:", item.get("source_name"))
            print("TITLE:", item.get("title"))
            print("SOURCE TYPE:", item.get("source_type"))
            print("CONTENT:", str(item.get("content", ""))[:500])
        print("========== END EVIDENCE DEBUG ==========\n")

        if not evidence:
            fallback = state.get("evidence", []) or []
            evidence = _round_robin_evidence(
                [{"question": "fallback", "evidence": fallback}],
                max_items=max_evidence,
            )

        if not evidence:
            return {
                "status": "insufficient_evidence",
                "answer": "",
                "answer_claims": [],
                "evidence": [],
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "answer_generation",
                    "status": "skipped",
                    "reason": "No evidence.",
                }],
            }

        try:
            # Keep the evidence order identical for answer and citation IDs.
            result = _dump(ag.generate(state["question"], evidence))
            result_status = result.get("status", "error")
            claims = [_dump(x) for x in result.get("claims", [])]

            partial_evidence = state.get("evidence_grade", {}).get(
                "partial_supported", False
            )
            if result_status == "success" and not partial_evidence:
                graph_status = "answer_generated"
            elif result_status in {"success", "needs_review"}:
                graph_status = "answer_needs_review"
            elif result_status == "insufficient_evidence":
                graph_status = "insufficient_evidence"
            else:
                graph_status = "failed"

            return {
                "evidence": evidence,
                "answer": result.get("answer", ""),
                "answer_claims": claims,
                "status": graph_status,
                "error": result.get("error"),
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "answer_generation",
                    "status": result_status,
                    "evidence_selection": "round_robin_v5",
                    "generation_mode": result.get("generation_mode", "llm"),
                    "execution_time": round(time.perf_counter() - start, 3),
                    "generation_time": result.get("generation_time", 0.0),
                    "evidence_count": result.get("evidence_count", len(evidence)),
                    "claim_count": len(claims),
                    "error": result.get("error"),
                    "selected_evidence_count": len(evidence),
                    "abstained": result_status == "insufficient_evidence",
                }],
            }
        except Exception as exc:
            return {
                "status": "failed",
                "answer": "",
                "error": str(exc),
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "answer_generation",
                    "status": "failed",
                    "error": str(exc),
                }],
            }

    def completeness_node(state):
        try:
            report = _dump(ce.evaluate(
                state.get("sub_questions", []),
                state.get("answer_claims", []),
            ))
            incomplete = report.get("status") == "incomplete"
            generation_already_needs_review = state.get("status") == "answer_needs_review"
            next_status = (
                "answer_needs_review"
                if incomplete or generation_already_needs_review
                else "answer_generated"
            )
            return {
                "status": next_status,
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "completeness_evaluation",
                    "status": report.get("status", "not_assessed"),
                    "complete": report.get("complete", False),
                    "summary": report.get("summary", ""),
                    "checks": report.get("checks", []),
                    "limitations": report.get("limitations", []),
                }],
            }
        except Exception as exc:
            # A failed completeness check must not silently certify the answer.
            return {
                "status": "answer_needs_review",
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "completeness_evaluation", "status": "error",
                    "error": str(exc)}],
            }

    def validate_node(state):
        try:
            evidence = [
                {"evidence_id": f"E{i}", **item}
                for i, item in enumerate(state.get("evidence", []), 1)
            ]
            result = _dump(cv.validate(state.get("answer_claims", []), evidence))
            validation_status = result.get("status", "invalid")
            generation_needs_review = state.get("status") == "answer_needs_review"

            if validation_status == "invalid":
                final_status, answer = "citation_invalid", ""
            elif validation_status == "needs_review" or generation_needs_review:
                final_status, answer = "needs_review", state.get("answer", "")
            else:
                final_status, answer = "completed", state.get("answer", "")

            citations = [
                _dump(ref) for claim in result.get("results", [])
                for ref in claim.get("cited_evidence", [])
            ]
            return {
                "citation_validation": result, "citations": citations,
                "answer": answer, "status": final_status, "error": None,
                "execution_trace": state.get("execution_trace", []) + [{
                    "node": "citation_validation", "status": validation_status,
                    "generation_needs_review": generation_needs_review,
                    "claim_count": result.get("total_claims", 0),
                    "valid_claims": result.get("valid_claims", 0),
                    "invalid_claims": result.get("invalid_claims", 0),
                    "claims_needing_review": result.get("claims_needing_review", 0)}],
            }
        except Exception as exc:
            return {"status": "failed", "answer": "", "error": str(exc),
                    "execution_trace": state.get("execution_trace", []) + [{
                        "node": "citation_validation", "status": "failed", "error": str(exc)}]}

    workflow = StateGraph(AgentState)
    for name, fn in [
        ("planner", planner_node), ("retrieve", retrieval_node),
        ("grade", grading_node), ("rewrite", rewrite_node),
        ("generate", generate_node), ("evaluate", completeness_node),
        ("validate", validate_node),
    ]:
        workflow.add_node(name, fn)

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges(
        "planner", route_after_planner, {"retrieve": "retrieve", "end": END}
    )
    workflow.add_conditional_edges(
        "retrieve", route_after_retrieval, {"grade": "grade", "end": END}
    )
    workflow.add_conditional_edges(
        "grade", route_after_grading,
        {"rewrite": "rewrite", "generate": "generate",
         "generate_partial": "generate", "end": END},
    )
    workflow.add_conditional_edges(
        "rewrite", route_after_rewrite,
        {"retrieve": "retrieve", "generate_partial": "generate", "end": END},
    )
    workflow.add_conditional_edges(
        "generate", route_after_generation, {"evaluate": "evaluate", "end": END}
    )
    workflow.add_conditional_edges(
        "evaluate", route_after_completeness, {"validate": "validate"}
    )
    workflow.add_edge("validate", END)
    return workflow.compile()


def run_research(question: str, custom_retriever=None, **components) -> dict:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if custom_retriever is not None:
        components["custom_retriever"] = custom_retriever
    graph = build_graph(
        custom_planner=components.get("custom_planner", planner),
        custom_retriever=components.get("custom_retriever", retriever),
        custom_grader=components.get("custom_grader", grader),
        custom_rewriter=components.get("custom_rewriter", rewriter),
        custom_answer_generator=components.get("custom_answer_generator", answer_generator),
        custom_citation_validator=components.get("custom_citation_validator", citation_validator),
        custom_completeness_evaluator=components.get(
            "custom_completeness_evaluator", completeness_evaluator
        ),
    )
    initial: AgentState = {
        "question": question.strip(), "current_question": question.strip(),
        "execution_trace": [], "question_evidence": [], "grade_history": [],
        "retry_sub_questions": [], "rewritten_queries": [], "source_results": [],
        "retrieval_results": [], "answer_claims": [], "citations": [],
        "status": "started", "retry_count": 0, "max_retries": 1,
        "token_usage": 0, "estimated_cost": 0.0,
    }
    return graph.invoke(initial, config={"recursion_limit": 15})

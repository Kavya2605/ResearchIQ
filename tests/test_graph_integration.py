from dataclasses import dataclass
from types import SimpleNamespace
import src.agents.graph as graph_module
from src.agents.planner import ResearchPlan, SubQuestion
from src.agents.rewriter import QueryRewriter


class FakePlanner:
    def __init__(self, fail=False): self.fail = fail
    def create_plan(self, question):
        if self.fail: raise RuntimeError("Mock planner failure")
        return ResearchPlan(sub_questions=[SubQuestion(
            question="Explain vector database retrieval",
            source="documents", reason="Retrieve technical information")]), 0.5


class FakeRetriever:
    def __init__(self, fail=False): self.calls, self.fail = [], fail
    def retrieve(self, sub_questions):
        if self.fail: raise RuntimeError("Mock retrieval failure")
        self.calls.append(sub_questions)
        qev = []
        for item in sub_questions:
            original = item.get("original_question", item["question"])
            qev.append({"question": original, "retrieval_question": item["question"],
                        "evidence": [{"source_type": "documents", "source_id": "doc-1",
                                      "source_name": "Test document", "title": "Vector database retrieval",
                                      "content": "Vector databases retrieve relevant documents using embeddings.",
                                      "relevance_score": 0.9}]})
        return {"evidence": [], "question_evidence": qev, "source_results": [],
                "execution_trace": [], "status": "success", "evidence_count": 1}


@dataclass
class FakeGrade:
    question: str
    status: str
    missing_terms: list
    needs_retry: bool
    def model_dump(self):
        return {"question": self.question, "status": self.status,
                "relevance_score": 1.0 if self.status == "sufficient" else 0.1,
                "evidence_count": 1, "matched_terms": [], "missing_terms": self.missing_terms,
                "reason": "Mock grading result", "needs_retry": self.needs_retry}


class FakeGrader:
    def __init__(self, statuses): self.statuses, self.calls = list(statuses), 0
    def grade(self, question, evidence):
        status = self.statuses[min(self.calls, len(self.statuses)-1)]
        self.calls += 1
        return FakeGrade(question, status,
                         ["vector database architecture"] if status != "sufficient" else [],
                         status != "sufficient")


class FakeAnswerGenerator:
    def __init__(self, status="success", bad_id=False):
        self.status, self.bad_id, self.calls = status, bad_id, 0
    def generate(self, question, evidence):
        self.calls += 1
        if self.status == "error":
            return SimpleNamespace(status="error", answer="", claims=[], limitations=[],
                                   evidence_count=len(evidence), generation_time=0.01,
                                   error="Mock generation failure")
        claim = {"text": "Vector databases retrieve relevant documents using embeddings.",
                 "evidence_ids": ["E999" if self.bad_id else "E1"]}
        return SimpleNamespace(status=self.status, answer=claim["text"] + " [E1]",
                               claims=[claim] if self.status == "success" else [],
                               limitations=[], evidence_count=len(evidence),
                               generation_time=0.01, error=None)


class FakeCitationValidator:
    def __init__(self, status="success"): self.status, self.calls = status, 0
    def validate(self, claims, evidence):
        self.calls += 1
        invalid = self.status == "invalid"
        return {"status": self.status, "total_claims": len(claims),
                "valid_claims": len(claims) if self.status == "success" else 0,
                "invalid_claims": len(claims) if invalid else 0,
                "claims_needing_review": len(claims) if self.status == "needs_review" else 0,
                "results": [{"claim": c["text"], "status": self.status,
                             "cited_evidence": [{"evidence_id": "E1", "source_type": "documents",
                                                 "source_name": "Test document", "title": "Vector database retrieval"}],
                             "unknown_evidence_ids": ["E999"] if invalid else [],
                             "support_overlap": 0.8,
                             "support_status": "likely_supported" if self.status == "success" else "needs_review",
                             "issues": []} for c in claims],
                "summary": ["mock validation"]}


def configure_graph(monkeypatch, statuses, planner_failure=False, retrieval_failure=False,
                    generator=None, validator=None):
    fake_planner = FakePlanner(planner_failure)
    fake_retriever = FakeRetriever(retrieval_failure)
    fake_grader = FakeGrader(statuses)
    monkeypatch.setattr(graph_module, "planner", fake_planner)
    monkeypatch.setattr(graph_module, "retriever", fake_retriever)
    monkeypatch.setattr(graph_module, "grader", fake_grader)
    monkeypatch.setattr(graph_module, "rewriter", QueryRewriter(max_retries=1))
    monkeypatch.setattr(graph_module, "answer_generator", generator or FakeAnswerGenerator())
    monkeypatch.setattr(graph_module, "citation_validator", validator or FakeCitationValidator())
    return fake_retriever, fake_grader


def test_end_to_end_sufficient_evidence_generates_and_validates(monkeypatch):
    retriever, grader = configure_graph(monkeypatch, ["sufficient"])
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "completed"
    assert result["retry_count"] == 0
    assert len(retriever.calls) == 1 and grader.calls == 1
    assert result["answer"]
    assert result["citation_validation"]["status"] == "success"


def test_end_to_end_retry_success(monkeypatch):
    retriever, grader = configure_graph(monkeypatch, ["weak", "sufficient"])
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "completed"
    assert result["retry_count"] == 1
    assert len(retriever.calls) == 2 and grader.calls == 2
    retry_item = retriever.calls[1][0]
    assert retry_item["original_question"] == "Explain vector database retrieval"
    assert retry_item["question"] != retry_item["original_question"]
    assert result["question_evidence"][0]["question"] == "Explain vector database retrieval"
    assert result["question_evidence"][0]["retrieval_question"] == retry_item["question"]


def test_end_to_end_retry_exhausted_does_not_generate(monkeypatch):
    generator = FakeAnswerGenerator()
    retriever, grader = configure_graph(monkeypatch, ["weak", "weak"], generator=generator)
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "evidence_insufficient"
    assert result["retry_count"] == 1
    assert len(retriever.calls) == 2 and grader.calls == 2
    assert generator.calls == 0


def test_planner_failure_stops_workflow(monkeypatch):
    configure_graph(monkeypatch, ["sufficient"], planner_failure=True)
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "failed" and result["error"]


def test_retrieval_failure_stops_workflow(monkeypatch):
    configure_graph(monkeypatch, ["sufficient"], retrieval_failure=True)
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "failed"
    assert any(x["node"] == "retrieval" and x["status"] == "failed"
               for x in result["execution_trace"])


def test_generation_failure_stops_before_citation_validation(monkeypatch):
    validator = FakeCitationValidator()
    configure_graph(monkeypatch, ["sufficient"], generator=FakeAnswerGenerator("error"),
                    validator=validator)
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "failed"
    assert result["answer"] == ""
    assert validator.calls == 0


def test_invalid_citation_suppresses_answer(monkeypatch):
    configure_graph(monkeypatch, ["sufficient"],
                    generator=FakeAnswerGenerator(bad_id=True),
                    validator=FakeCitationValidator("invalid"))
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "citation_invalid"
    assert result["answer"] == ""
    assert result["citation_validation"]["invalid_claims"] == 1


def test_needs_review_is_exposed_not_marked_verified(monkeypatch):
    configure_graph(monkeypatch, ["sufficient"],
                    validator=FakeCitationValidator("needs_review"))
    result = graph_module.run_research("Explain vector database retrieval")
    assert result["status"] == "needs_review"
    assert result["answer"]
    assert result["citation_validation"]["claims_needing_review"] == 1

from benchmark.run_benchmark import _score_screen, _text, _is_refusal


def test_text_does_not_duplicate_answer_claims():
    result = {
        "answer": "Self attention relates sequence positions.",
        "answer_claims": [{"text": "Self attention relates sequence positions."}],
    }
    assert _text(result) == "Self attention relates sequence positions."


def test_text_uses_claims_when_rendered_answer_is_empty():
    result = {"answer": "", "answer_claims": [{"text": "A supported claim."}]}
    assert _text(result) == "A supported claim."


def test_failed_status_is_not_automatically_a_correct_refusal():
    assert not _is_refusal("failed", "")
    assert _is_refusal("insufficient_evidence", "")


def test_normal_case_requires_concepts_sources_and_valid_citations():
    passed, reasons = _score_screen(
        expected=["embeddings"], concept_coverage=1.0,
        expected_sources=["rag.pdf"], source_coverage=1.0,
        answer="Embeddings support retrieval.", citation_total=1,
        citation_invalid=0, expected_refusal=False, final_status="success",
    )
    assert passed
    assert reasons == []


def test_normal_case_fails_when_expected_source_is_missing():
    passed, reasons = _score_screen(
        expected=["embeddings"], concept_coverage=1.0,
        expected_sources=["rag.pdf"], source_coverage=0.0,
        answer="Embeddings support retrieval.", citation_total=1,
        citation_invalid=0, expected_refusal=False, final_status="success",
    )
    assert not passed
    assert "expected_source_coverage_below_1.00" in reasons


def test_refusal_case_does_not_pass_on_generic_failure_status():
    passed, reasons = _score_screen(
        expected=[], concept_coverage=None, expected_sources=[], source_coverage=None,
        answer="", citation_total=0, citation_invalid=0,
        expected_refusal=True, final_status="failed",
    )
    assert not passed
    assert reasons == ["expected_refusal_not_observed"]

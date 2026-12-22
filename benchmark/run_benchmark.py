"""Run the ResearchIQ evaluation set and write JSON/CSV reports.

Run from the ResearchIQ project root:
    py -m benchmark.run_benchmark

This invokes the same execute_research service used by the API. It can make
Ollama and Tavily calls and may take several minutes. Web-dependent cases need
network access and a valid Tavily key. Do not commit secrets or result files
containing private document excerpts.

The screen is deliberately stricter than a keyword-only check: expected
concepts, configured source coverage, and available citation validation must
all pass. It remains a heuristic screen and requires manual review.
"""
from __future__ import annotations

import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.service import execute_research

DATASET = Path(__file__).with_name("questions.json")
RESULTS = Path(__file__).with_name("results")


def _claim_text(claim: Any) -> str:
    if isinstance(claim, dict):
        return str(claim.get("text", ""))
    return str(getattr(claim, "text", ""))


def _text(result: dict[str, Any]) -> str:
    """Use the rendered answer once; use claims only when answer is absent."""
    answer = str(result.get("answer") or "").strip()
    if answer:
        return answer
    claims = result.get("answer_claims") or []
    return " ".join(text for text in (_claim_text(c).strip() for c in claims) if text)


def _source_names(result: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for item in (result.get("evidence", []) or []) + (result.get("citations", []) or []):
        if isinstance(item, dict):
            for field in ("source_name", "title", "url"):
                value = item.get(field)
                if value:
                    names.add(str(value).casefold())
    return names


def _concept_found(text: str, concept: str, aliases: dict[str, list[str]]) -> bool:
    haystack = text.casefold()
    variants = [concept, *(aliases.get(concept, []) or [])]
    return any(str(v).casefold() in haystack for v in variants if v)


def _is_refusal(status: str, answer: str) -> bool:
    """Do not count generic failures or citation errors as correct abstentions."""
    if status == "insufficient_evidence":
        return True
    lowered = answer.casefold()
    refusal_phrases = (
        "insufficient evidence", "not enough evidence", "not available in the",
        "does not contain", "do not contain", "not present in the supplied",
        "cannot determine from the available", "can't determine from the available",
    )
    return any(phrase in lowered for phrase in refusal_phrases)


def _score_screen(
    *, expected: list[str], concept_coverage: float | None,
    expected_sources: list[str], source_coverage: float | None,
    answer: str, citation_total: int, citation_invalid: int,
    expected_refusal: bool, final_status: str,
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if expected_refusal:
        passed = _is_refusal(final_status, answer)
        if not passed:
            failures.append("expected_refusal_not_observed")
        return passed, failures

    if not expected or concept_coverage is None or concept_coverage < 0.6:
        failures.append("concept_coverage_below_0.60")
    if expected_sources and (source_coverage is None or source_coverage < 1.0):
        failures.append("expected_source_coverage_below_1.00")
    if answer.strip():
        if citation_total <= 0:
            failures.append("citation_validation_missing")
        elif citation_invalid > 0:
            failures.append("invalid_citations_present")
    if final_status in {"failed", "error", "citation_invalid", "benchmark_error"}:
        failures.append("application_status_not_successful")
    return not failures, failures


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = execute_research(case["question"])
        elapsed = round(time.perf_counter() - started, 3)
        answer = _text(result)
        expected = case.get("expected_concepts", []) or []
        aliases = case.get("aliases", {}) or {}
        found = [concept for concept in expected if _concept_found(answer, concept, aliases)]
        concept_coverage = round(len(found) / len(expected), 3) if expected else None

        final_status = str(result.get("status", "unknown"))
        expected_sources = [str(x).casefold() for x in case.get("expected_sources", []) or []]
        observed_sources = _source_names(result)
        source_hits = [
            source for source in expected_sources
            if any(source in observed for observed in observed_sources)
        ]
        source_coverage = (
            round(len(source_hits) / len(expected_sources), 3) if expected_sources else None
        )

        trace = result.get("execution_trace", []) or []
        generation_modes = [
            str(x.get("generation_mode")) for x in trace
            if isinstance(x, dict) and x.get("generation_mode")
        ]
        retry_count = max(
            [int(x.get("retry_count", 0)) for x in trace if isinstance(x, dict)] or [0]
        )
        citation_validation = result.get("citation_validation") or {}
        citation_total = int(citation_validation.get("total_claims", 0) or 0)
        citation_invalid = int(citation_validation.get("invalid_claims", 0) or 0)
        citation_validity = (
            round((citation_total - citation_invalid) / citation_total, 3)
            if citation_total > 0 else None
        )
        expected_refusal = bool(case.get("expect_insufficient"))
        refusal_observed = _is_refusal(final_status, answer)
        passed, failure_reasons = _score_screen(
            expected=expected,
            concept_coverage=concept_coverage,
            expected_sources=expected_sources,
            source_coverage=source_coverage,
            answer=answer,
            citation_total=citation_total,
            citation_invalid=citation_invalid,
            expected_refusal=expected_refusal,
            final_status=final_status,
        )

        return {
            "id": case["id"], "category": case["category"],
            "question": case["question"], "status": final_status,
            "passed_screen": passed, "screen_failure_reasons": failure_reasons,
            "latency_seconds": elapsed,
            "concept_coverage": concept_coverage,
            "matched_concepts": found,
            "missing_concepts": [x for x in expected if x not in found],
            "expected_refusal": expected_refusal,
            "refusal_observed": refusal_observed if expected_refusal else None,
            "expected_sources": case.get("expected_sources", []),
            "matched_expected_sources": source_hits,
            "source_coverage": source_coverage,
            "citation_validity": citation_validity,
            "citation_claim_count": citation_total,
            "citation_invalid_claim_count": citation_invalid,
            "retry_count": retry_count,
            "generation_modes": generation_modes,
            "planner_subquestion_count": len(result.get("sub_questions", []) or []),
            "error": result.get("error"),
            "answer_preview": answer[:1600],
            "manual_review_required": True,
            "manual_review_note": case.get(
                "notes", "Keyword and structural checks do not establish semantic correctness."
            ),
        }
    except Exception as exc:
        return {
            "id": case.get("id", "unknown"), "category": case.get("category", "unknown"),
            "question": case.get("question", ""), "status": "benchmark_error",
            "passed_screen": False, "screen_failure_reasons": ["benchmark_execution_error"],
            "latency_seconds": round(time.perf_counter() - started, 3),
            "error": f"{type(exc).__name__}: {exc}", "manual_review_required": True,
        }


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"Running {len(cases)} cases from {dataset['benchmark_name']}")
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']} ({case['category']}) ...", flush=True)
        row = evaluate_case(case)
        rows.append(row)
        print(
            f"    status={row['status']} pass_screen={row['passed_screen']} "
            f"latency={row['latency_seconds']}s",
            flush=True,
        )

    latencies = [r["latency_seconds"] for r in rows if r.get("status") != "benchmark_error"]
    summary = {
        "benchmark_name": dataset["benchmark_name"],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(rows),
        "execution_errors": sum(r.get("status") == "benchmark_error" for r in rows),
        "screen_passes": sum(bool(r.get("passed_screen")) for r in rows),
        "screen_pass_rate": round(
            sum(bool(r.get("passed_screen")) for r in rows) / len(rows), 3
        ) if rows else 0,
        "mean_latency_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "by_category": {},
        "limitations": [
            "Concept coverage uses literal/alias keyword matching and is not semantic evaluation.",
            "Expected-source coverage checks source names, not whether each source supports the claim.",
            "Citation validation is structural and lexical; it does not prove semantic entailment.",
            "Web-dependent cases require manual freshness and source-quality review.",
            "Every case requires manual review; a passed screen is not proof of answer correctness.",
            "The benchmark does not estimate monetary cost because reliable token/provider billing data is not populated.",
        ],
    }
    for category in sorted({r.get("category", "unknown") for r in rows}):
        group = [r for r in rows if r.get("category") == category]
        summary["by_category"][category] = {
            "cases": len(group),
            "screen_passes": sum(bool(r.get("passed_screen")) for r in group),
            "pass_rate": round(
                sum(bool(r.get("passed_screen")) for r in group) / len(group), 3
            ) if group else 0,
            "mean_latency_seconds": round(
                statistics.mean([r["latency_seconds"] for r in group]), 3
            ) if group else None,
        }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS / f"benchmark_{stamp}.json"
    csv_path = RESULTS / f"benchmark_{stamp}.csv"
    json_path.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })
    print("\nBenchmark complete")
    print(json.dumps(summary, indent=2))
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")


if __name__ == "__main__":
    main()

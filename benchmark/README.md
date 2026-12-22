# ResearchIQ Evaluation Benchmark v1

This benchmark is designed around the supplied ResearchIQ code and the documents in `ResearchIQ/documents/`.

## Included

- `questions.json`: 15 cases: 3 single-document, 3 multi-document, 3 document+web, 3 multi-hop, and 3 unsupported.
- `run_benchmark.py`: invokes `app.service.execute_research()` for each case and writes timestamped JSON and CSV reports to `benchmark/results/`.

## Install / run

Run these commands from the `D:\ResearchIQ` project root after copying this `benchmark` folder into the project:

```powershell
# Confirm the local services/configuration first
ollama list

# Run the benchmark serially (can take several minutes)
py -m benchmark.run_benchmark
```

The web cases require network access and a valid Tavily API key. Do not paste API keys into source code or reports. The script runs one research task at a time to avoid overloading the local Ollama model.

## What is measured

- Screen pass rate using expected concepts or refusal detection.
- Expected-source coverage (best effort based on returned evidence/citations).
- Citation structural validity rate from the graph's citation-validation result.
- Retry count, generation mode, planner sub-question count, and latency.
- Per-category pass rate and latency summaries.

## Important evaluation caveats

1. The `passed_screen` value is only a lightweight automated screen. It uses exact phrase/alias matching and a provisional 60% concept-coverage threshold. It is not a semantic judge and must not be presented as a factual accuracy score.
2. Citation validation in the current project checks evidence IDs, metadata and lexical overlap. It does not prove that a source entails a claim.
3. Review all document+web cases manually for authoritative sources, freshness and correctness.
4. Review unsupported cases manually to ensure the system did not include a fabricated answer alongside a refusal phrase.
5. Several source documents are research papers or fictional practice fixtures. In particular, crop-yield numbers and sample ML configurations are explicitly fictional and must remain labeled as such.
6. Cost is not calculated because current `AgentState.token_usage` and `estimated_cost` are initialized but not populated reliably by the pipeline.

## Suggested manual review sheet

For every case, record: factual correctness (0-2), completeness (0-2), citation entailment (0-2), source quality (0-2), and appropriate uncertainty/refusal (0-2). Keep the human score separate from the automated screen.

## Security before committing

The uploaded project archive contained a `.env` file and an empty `.gitignore`. Do not commit `.env`, API keys, ChromaDB data, virtual environments, or generated benchmark reports containing private content. If the archived `.env` contained a real Tavily/API credential, rotate it. Use a `.env.example` with placeholder values only.

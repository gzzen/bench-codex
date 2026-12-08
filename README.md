# bench-codex

Minimal, extensible Docker-isolated benchmark framework for evaluating `codex` (using the `deepseek` profile) on [BixBench](../bixbench/).

## Architecture

- **`src/bench_codex/`**: Benchmark orchestrator
  - `benchmarks/bixbench.py`: Groups `BixBench.jsonl` by capsule (59 capsules / 205 questions) and extracts **only** `CapsuleData-*` files (excluding `CapsuleNotebook-*` ground-truth notebooks and `__MACOSX`).
  - `prompts.py`: Injects questions only with zero output-format constraints.
  - `agents/codex_docker.py`: Runs the host's static `codex` binary inside an ephemeral Python + R Docker container with an isolated `CODEX_HOME` (`deepseek.config.toml` + `models.json`) and web search disabled by default.
- **`packages/answer_extractor/`**: Standalone, migratable LLM answer extractor package (zero imports from `bench_codex` or `bixbench_evaluator`).
- **`packages/bixbench_evaluator/`**: Standalone, migratable BixBench evaluator enforcing `str_verifier`, `range_verifier`, and `llm_verifier` (zero imports from `bench_codex` or `answer_extractor`).

## Setup

1. Create `.env` from `.env.example` and set `DEEPSEEK_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Build the minimal Docker image (Python 3.12 + `uv` + core scientific Python + `r-base-core`):
   ```bash
   uv run bench-codex build-image
   ```

## Usage

List BixBench capsules:
```bash
uv run bench-codex list-capsules
```

Run Codex on specific capsule(s) and evaluate:
```bash
uv run bench-codex run --capsule bix-1
```

Run with concurrency or skip immediate evaluation:
```bash
uv run bench-codex run --limit 5 --concurrency 2 --no-eval
```

Evaluate (or re-evaluate) a saved run directory:
```bash
uv run bench-codex eval runs/<run_id>
uv run bench-codex eval runs/<run_id> --reuse-extracted
```

## Tests

```bash
uv run pytest tests/
uv run --directory packages/answer_extractor pytest
uv run --directory packages/bixbench_evaluator pytest
```

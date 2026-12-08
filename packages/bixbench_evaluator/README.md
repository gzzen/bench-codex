# bixbench-evaluator

Standalone evaluator implementing BixBench's three verification modes:
- `str_verifier`
- `range_verifier`
- `llm_verifier`

## Environment Variables (for `llm_verifier`)

Loaded automatically from `.env` if present:

- `DEEPSEEK_API_KEY` (default API key; overridden by `EVAL_LLM_API_KEY` or `VERIFIER_LLM_API_KEY`)
- `VERIFIER_LLM_BASE_URL` / `EVAL_LLM_BASE_URL` (default: `https://api.deepseek.com`)
- `VERIFIER_LLM_MODEL` / `EVAL_LLM_MODEL` (default: `deepseek-chat`)

## Usage

```python
from bixbench_evaluator import BixBenchEvaluator, EvalItem

evaluator = BixBenchEvaluator.from_env()
results, summary = evaluator.evaluate_all([
    EvalItem(
        question_id="bix-10-q1",
        question="What is the odds ratio...",
        ideal="(1.50,1.54)",
        eval_mode="range_verifier",
        predicted="1.52",
    ),
])
```

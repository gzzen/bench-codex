# answer-extractor

Standalone, benchmark-agnostic LLM answer extractor for pulling per-question answers out of unconstrained agent responses.

## Environment Variables

Loaded automatically from `.env` if present:

- `DEEPSEEK_API_KEY` (default API key; overridden by `EVAL_LLM_API_KEY` or `EXTRACTOR_LLM_API_KEY`)
- `EXTRACTOR_LLM_BASE_URL` / `EVAL_LLM_BASE_URL` (default: `https://api.deepseek.com`)
- `EXTRACTOR_LLM_MODEL` / `EVAL_LLM_MODEL` (default: `deepseek-chat`)

## Usage

```python
from answer_extractor import ExtractionQuestion, LLMAnswerExtractor

extractor = LLMAnswerExtractor.from_env()
answers = extractor.extract(
    raw_output=agent_text,
    questions=[
        ExtractionQuestion(id="q1", question="What is the p-value?"),
    ],
)
```

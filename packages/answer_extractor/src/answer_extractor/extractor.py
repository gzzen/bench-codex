from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

from dotenv import load_dotenv
from openai import OpenAI

from .models import ExtractedAnswer, ExtractionQuestion

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

SYSTEM_PROMPT = """You are a precise answer extractor.
You will be given:
1. A list of questions with IDs.
2. An AI agent's raw, unconstrained final response attempting to answer those questions.

Your job is ONLY to extract the final answer the agent gave for each question.
Strict rules:
- Do NOT solve, recalculate, verify, or correct the agent's answers.
- Preserve the agent's exact numeric precision, notation, sign, and units (e.g., "%" or scientific notation) as stated in the agent's final answer.
- Extract a concise final answer value (not a full paragraph explanation), while keeping enough specificity if the question asks for a descriptive/qualitative answer.
- If the agent did not provide an answer for a question, stated it could not determine the answer, or skipped it, set "answer" to null.
- Include a brief verbatim quote from the agent's response in "evidence" supporting each extraction (or "" if unanswered).
- Return ONLY a valid JSON object matching this exact schema:
{
  "answers": [
    {
      "id": "<question_id>",
      "answer": "<concise extracted answer or null>",
      "evidence": "<short verbatim excerpt>"
    }
  ]
}"""


class ChatCompletionClient(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAICompatibleChatClient:
    """Thin wrapper over an OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return content or ""


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


def parse_extraction_json(
    raw_json: str,
    questions: Sequence[ExtractionQuestion],
) -> dict[str, ExtractedAnswer]:
    cleaned = _strip_code_fences(raw_json)
    payload: Any = json.loads(cleaned)
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), list):
        raise ValueError("Extractor response JSON must be an object with an 'answers' list")

    by_id: dict[str, ExtractedAnswer] = {}
    for entry in payload["answers"]:
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        qid = str(entry["id"])
        raw_ans = entry.get("answer")
        if raw_ans is None:
            ans_str: str | None = None
        else:
            s = str(raw_ans).strip()
            ans_str = s if s else None
        evidence = str(entry.get("evidence") or "").strip()
        by_id[qid] = ExtractedAnswer(question_id=qid, answer=ans_str, evidence=evidence)

    result: dict[str, ExtractedAnswer] = {}
    for q in questions:
        result[q.id] = by_id.get(q.id, ExtractedAnswer(question_id=q.id, answer=None, evidence=""))
    return result


def build_extraction_user_prompt(
    raw_output: str,
    questions: Sequence[ExtractionQuestion],
) -> str:
    q_lines = [f"- ID: {q.id}\n  Question: {q.question.strip()}" for q in questions]
    questions_block = "\n".join(q_lines)
    return (
        f"## Questions\n{questions_block}\n\n"
        f"## Agent Response\n{raw_output.strip()}\n\n"
        "Extract the final answer for every listed question ID as JSON."
    )


class LLMAnswerExtractor:
    """Extracts per-question answers from an unconstrained agent response."""

    def __init__(
        self,
        client: ChatCompletionClient,
        max_retries: int = 2,
    ) -> None:
        self._client = client
        self._max_retries = max(0, max_retries)

    @classmethod
    def from_env(
        cls,
        dotenv_path: Path | str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> LLMAnswerExtractor:
        load_dotenv(dotenv_path=dotenv_path)
        resolved_key = (
            api_key
            or os.getenv("EXTRACTOR_LLM_API_KEY")
            or os.getenv("EVAL_LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Missing API key for answer extractor. "
                "Set DEEPSEEK_API_KEY (or EVAL_LLM_API_KEY / EXTRACTOR_LLM_API_KEY) in .env or environment."
            )
        resolved_base_url = (
            base_url
            or os.getenv("EXTRACTOR_LLM_BASE_URL")
            or os.getenv("EVAL_LLM_BASE_URL")
            or DEFAULT_BASE_URL
        )
        resolved_model = (
            model
            or os.getenv("EXTRACTOR_LLM_MODEL")
            or os.getenv("EVAL_LLM_MODEL")
            or DEFAULT_MODEL
        )
        client = OpenAICompatibleChatClient(
            api_key=resolved_key,
            base_url=resolved_base_url,
            model=resolved_model,
            temperature=temperature,
        )
        return cls(client=client, max_retries=max_retries)

    def extract(
        self,
        raw_output: str,
        questions: Sequence[ExtractionQuestion],
    ) -> dict[str, ExtractedAnswer]:
        if not questions:
            return {}
        if not raw_output or not raw_output.strip():
            return {
                q.id: ExtractedAnswer(question_id=q.id, answer=None, evidence="")
                for q in questions
            }

        user_prompt = build_extraction_user_prompt(raw_output, questions)
        last_error: Exception | None = None
        for _ in range(self._max_retries + 1):
            try:
                raw_json = self._client.complete_json(SYSTEM_PROMPT, user_prompt)
                return parse_extraction_json(raw_json, questions)
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"Failed to extract answers after {self._max_retries + 1} attempts: {last_error}"
        ) from last_error

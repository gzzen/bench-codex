from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

_NUM_PATTERN = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_RE = re.compile(rf"^\s*\(\s*({_NUM_PATTERN})\s*,\s*({_NUM_PATTERN})\s*\)\s*$")
_SCI_TIMES_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:x|×|\*)\s*10\s*(?:\^|\*\*)\s*\(?\s*([+-]?\d+)\s*\)?\s*$",
    flags=re.IGNORECASE,
)

LLM_VERIFIER_SYSTEM_PROMPT = """You are an expert bioinformatics benchmark grader for BixBench.
You will be given:
- A bioinformatics research question
- The reference (ideal) answer
- A candidate predicted answer from an AI agent

Determine whether the predicted answer is scientifically and numerically equivalent to the ideal answer for the given question.
Guidelines:
- Accept equivalent representations (e.g., equivalent scientific notation, minor rounding differences consistent with the question, percentage vs decimal only when clearly representing the same quantity, synonymous biological/statistical terminology conveying the same meaning).
- Reject answers that are materially different in magnitude, opposite in direction/sign, name a different gene/pathway/category, or fail to answer the question.
- Return ONLY a valid JSON object matching this exact schema:
{
  "correct": true or false,
  "reason": "<brief one-sentence explanation>"
}"""


def _normalize_text(text: str) -> str:
    s = text.strip()
    # Strip matching outer quotes
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
        s = s[1:-1].strip()
    # Strip trailing period unless string looks numeric
    if s.endswith(".") and not re.fullmatch(r"[+-]?\d+\.", s):
        s = s[:-1].strip()
    # Collapse whitespace and normalize space before '%'
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+%", "%", s)
    return s.lower()


def parse_number(text: str | None) -> float | None:
    """Parse a numeric string (handling commas, %, ~, unicode minus, and 10^x notation)."""
    if text is None:
        return None
    s = text.strip()
    if not s:
        return None
    # Strip outer quotes / brackets
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
        s = s[1:-1].strip()
    # Normalize unicode minus and approximate prefixes
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"^(?:approximately|approx\.?|about|~|≈)\s*", "", s, flags=re.IGNORECASE)
    # Strip trailing '%'
    s = re.sub(r"\s*%$", "", s)
    # Remove thousands commas (only when comma is between digits)
    s_no_commas = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)

    # Check "a x 10^b" format
    m_sci = _SCI_TIMES_RE.match(s_no_commas)
    if m_sci:
        try:
            return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
        except ValueError:
            return None

    try:
        val = float(s_no_commas)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def parse_range(ideal: str) -> tuple[float, float]:
    """Parse a BixBench range string like '(1.50,1.54)' or '(-0.064,-0.084) ' into (low, high)."""
    match = _RANGE_RE.match(ideal)
    if not match:
        raise ValueError(f"Invalid range_verifier ideal format: {ideal!r}")
    a = float(match.group(1))
    b = float(match.group(2))
    return (min(a, b), max(a, b))


def verify_str(ideal: str, predicted: str | None) -> tuple[bool, str]:
    """BixBench str_verifier: normalized string equality with exact numeric-format equivalence."""
    if predicted is None or not predicted.strip():
        return False, "Missing prediction"

    norm_ideal = _normalize_text(ideal)
    norm_pred = _normalize_text(predicted)
    if norm_ideal == norm_pred:
        return True, "Exact normalized string match"

    # Allow exact numeric equivalence for formatted numbers (e.g., 4,550 vs 4550, 1.9E-05 vs 1.9e-5)
    # Only when neither string contains non-numeric delimiters like '-', ':', '/' (except leading sign/exponent)
    ideal_is_pct = norm_ideal.endswith("%")
    pred_is_pct = norm_pred.endswith("%")
    ideal_num = parse_number(norm_ideal)
    pred_num = parse_number(norm_pred)
    if ideal_num is not None and pred_num is not None:
        # Both numeric: check exact float equivalence (no loose rounding)
        # Disallow bare fraction/percent mismatch like 0.106 vs 10.6%, but allow 10.6 vs 10.6%
        if (ideal_is_pct == pred_is_pct) or (ideal_is_pct and not pred_is_pct):
            if math.isclose(ideal_num, pred_num, rel_tol=1e-9, abs_tol=0.0):
                return True, f"Exact numeric format match ({predicted!r} == {ideal!r})"

    return False, f"String mismatch: predicted={predicted!r}, ideal={ideal!r}"


def verify_range(ideal: str, predicted: str | None) -> tuple[bool, str]:
    """BixBench range_verifier: inclusive numeric range check handling reversed bounds."""
    low, high = parse_range(ideal)
    if predicted is None or not predicted.strip():
        return False, f"Missing prediction for range [{low}, {high}]"

    val = parse_number(predicted)
    if val is None:
        return False, f"Could not parse numeric value from {predicted!r} for range [{low}, {high}]"

    if low <= val <= high:
        return True, f"Value {val} within [{low}, {high}]"
    return False, f"Value {val} outside [{low}, {high}]"


class JudgeChatClient(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAICompatibleJudgeClient:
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


def _parse_judge_json(raw: str) -> tuple[bool, str]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        first, last = text.find("{"), text.rfind("}")
        if first != -1 and last != -1 and last > first:
            text = text[first : last + 1]
    data: Any = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("correct"), bool):
        raise ValueError(f"Judge JSON must contain boolean 'correct': {raw!r}")
    reason = str(data.get("reason") or "").strip()
    return data["correct"], reason


class LLMVerifier:
    """BixBench llm_verifier: LLM-as-a-judge semantic & numeric equivalence verifier."""

    def __init__(self, client: JudgeChatClient, max_retries: int = 2) -> None:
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
    ) -> LLMVerifier:
        load_dotenv(dotenv_path=dotenv_path)
        resolved_key = (
            api_key
            or os.getenv("VERIFIER_LLM_API_KEY")
            or os.getenv("EVAL_LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Missing API key for llm_verifier. "
                "Set DEEPSEEK_API_KEY (or EVAL_LLM_API_KEY / VERIFIER_LLM_API_KEY) in .env or environment."
            )
        resolved_base_url = (
            base_url
            or os.getenv("VERIFIER_LLM_BASE_URL")
            or os.getenv("EVAL_LLM_BASE_URL")
            or DEFAULT_BASE_URL
        )
        resolved_model = (
            model
            or os.getenv("VERIFIER_LLM_MODEL")
            or os.getenv("EVAL_LLM_MODEL")
            or DEFAULT_MODEL
        )
        client = OpenAICompatibleJudgeClient(
            api_key=resolved_key,
            base_url=resolved_base_url,
            model=resolved_model,
            temperature=temperature,
        )
        return cls(client=client, max_retries=max_retries)

    def verify(self, question: str, ideal: str, predicted: str | None) -> tuple[bool, str]:
        if predicted is None or not predicted.strip():
            return False, "Missing prediction"

        user_prompt = (
            f"Question:\n{question.strip()}\n\n"
            f"Ideal Answer:\n{ideal.strip()}\n\n"
            f"Predicted Answer:\n{predicted.strip()}\n\n"
            "Grade the predicted answer as JSON."
        )
        last_error: Exception | None = None
        for _ in range(self._max_retries + 1):
            try:
                raw = self._client.complete_json(LLM_VERIFIER_SYSTEM_PROMPT, user_prompt)
                return _parse_judge_json(raw)
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"LLM verifier failed after {self._max_retries + 1} attempts: {last_error}"
        ) from last_error

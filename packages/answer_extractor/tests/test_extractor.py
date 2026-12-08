from __future__ import annotations

import json
import pytest

from answer_extractor import ExtractionQuestion, LLMAnswerExtractor, parse_extraction_json


class FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._responses.pop(0)


def test_parse_extraction_json_plain_and_missing_id() -> None:
    questions = [
        ExtractionQuestion(id="q1", question="What is the p-value?"),
        ExtractionQuestion(id="q2", question="How many genes?"),
        ExtractionQuestion(id="q3", question="Which pathway?"),
    ]
    raw = json.dumps(
        {
            "answers": [
                {"id": "q1", "answer": "0.0002", "evidence": "padj = 0.0002"},
                {"id": "q2", "answer": None, "evidence": ""},
            ]
        }
    )
    parsed = parse_extraction_json(raw, questions)
    assert parsed["q1"].answer == "0.0002"
    assert parsed["q1"].evidence == "padj = 0.0002"
    assert parsed["q2"].answer is None
    assert parsed["q3"].answer is None


def test_parse_extraction_json_fenced_markdown() -> None:
    questions = [ExtractionQuestion(id="bix-1-q1", question="Q1")]
    raw = 'Here is the JSON:\n```json\n{"answers": [{"id": "bix-1-q1", "answer": "10.6%", "evidence": "10.6%"}]}\n```'
    parsed = parse_extraction_json(raw, questions)
    assert parsed["bix-1-q1"].answer == "10.6%"


def test_extractor_retries_on_malformed_json() -> None:
    questions = [ExtractionQuestion(id="q1", question="What is OR?")]
    client = FakeClient(
        [
            "not valid json",
            json.dumps({"answers": [{"id": "q1", "answer": "1.52", "evidence": "OR = 1.52"}]}),
        ]
    )
    extractor = LLMAnswerExtractor(client=client, max_retries=2)
    out = extractor.extract("We found OR = 1.52.", questions)
    assert out["q1"].answer == "1.52"
    assert len(client.calls) == 2


def test_extractor_empty_output_skips_llm_call() -> None:
    questions = [ExtractionQuestion(id="q1", question="What is OR?")]
    client = FakeClient([])
    extractor = LLMAnswerExtractor(client=client)
    out = extractor.extract("   ", questions)
    assert out["q1"].answer is None
    assert len(client.calls) == 0


def test_extractor_exhausts_retries() -> None:
    questions = [ExtractionQuestion(id="q1", question="What is OR?")]
    client = FakeClient(["bad", "still bad"])
    extractor = LLMAnswerExtractor(client=client, max_retries=1)
    with pytest.raises(RuntimeError, match="Failed to extract answers"):
        extractor.extract("Some text", questions)

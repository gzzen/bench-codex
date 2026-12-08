from __future__ import annotations

import json
import pytest

from bixbench_evaluator import (
    BixBenchEvaluator,
    EvalItem,
    LLMVerifier,
    parse_number,
    parse_range,
    verify_range,
    verify_str,
)


class FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._responses.pop(0)


@pytest.mark.parametrize(
    ("ideal", "expected"),
    [
        ("(1.50,1.54)", (1.50, 1.54)),
        ("(0.6 , 0.7)", (0.6, 0.7)),
        ("(-0.45, -0.35)", (-0.45, -0.35)),
        ("(-0.064,-0.084) ", (-0.084, -0.064)),
        ("(1.03E-07,1.23E-07)", (1.03e-7, 1.23e-7)),
        ("(1.13e-10,1.13e-12)", (1.13e-12, 1.13e-10)),
        ("(0,0.09)", (0.0, 0.09)),
    ],
)
def test_parse_range_bixbench_edge_cases(ideal: str, expected: tuple[float, float]) -> None:
    lo, hi = parse_range(ideal)
    assert lo == pytest.approx(expected[0])
    assert hi == pytest.approx(expected[1])


@pytest.mark.parametrize(
    ("ideal", "predicted", "expected"),
    [
        ("(1.50,1.54)", "1.52", True),
        ("(1.50,1.54)", "1.50", True),
        ("(1.50,1.54)", "1.54", True),
        ("(1.50,1.54)", "1.55", False),
        ("(24,26)", "25%", True),
        ("(-0.064,-0.084) ", "-0.070", True),
        ("(-0.064,-0.084) ", "−0.070", True),
        ("(1.03E-07,1.23E-07)", "1.1 x 10^-7", True),
        ("(157500,158000)", "157,750", True),
        ("(1.13e-10,1.13e-12)", "5e-11", True),
        ("(0.024,0.026)", "~0.025", True),
        ("(0.024,0.026)", "not a number", False),
        ("(0.024,0.026)", None, False),
    ],
)
def test_verify_range(ideal: str, predicted: str | None, expected: bool) -> None:
    ok, _ = verify_range(ideal, predicted)
    assert ok is expected


@pytest.mark.parametrize(
    ("ideal", "predicted", "expected"),
    [
        ("0.0002", "0.0002", True),
        ("0.0002", "0.00021", False),
        ("1.9E-05", "1.9e-5", True),
        ("4,550", "4550", True),
        ("10.6%", "10.6%", True),
        ("10.6%", "10.6 %", True),
        ("10.6%", "10.6", True),
        ("10.6%", "0.106", False),
        ("CDKN1A", "cdkn1a", True),
        ("CD14 Monocytes", "  CD14   monocytes. ", True),
        ("1-50", "1-50", True),
        ("5:1", "5:1", True),
        ("8/49", "8/49", True),
        ("Normal", None, False),
    ],
)
def test_verify_str(ideal: str, predicted: str | None, expected: bool) -> None:
    ok, _ = verify_str(ideal, predicted)
    assert ok is expected


def test_parse_number_scientific_and_commas() -> None:
    assert parse_number("5.107 x 10^-47") == pytest.approx(5.107e-47)
    assert parse_number("19,159") == pytest.approx(19159.0)
    assert parse_number("N/A") is None


def test_llm_verifier_and_evaluator_summary() -> None:
    judge = FakeJudgeClient(
        [
            "invalid",
            json.dumps({"correct": True, "reason": "Semantically identical pathway"}),
        ]
    )
    evaluator = BixBenchEvaluator(llm_verifier=LLMVerifier(client=judge, max_retries=2))
    items = [
        EvalItem("q1", "Q1", "CDKN1A", "str_verifier", "CDKN1A"),
        EvalItem("q2", "Q2", "(1.50,1.54)", "range_verifier", "1.60"),
        EvalItem("q3", "Q3", "Canonical glycolysis", "llm_verifier", "canonical glycolysis pathway"),
        EvalItem("q4", "Q4", "Downregulation", "llm_verifier", None),
    ]
    results, summary = evaluator.evaluate_all(items)
    assert [r.correct for r in results] == [True, False, True, False]
    assert len(judge.calls) == 2  # q4 short-circuited without LLM call
    assert summary.total == 4
    assert summary.correct == 2
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.by_mode["str_verifier"].accuracy == pytest.approx(1.0)
    assert summary.by_mode["range_verifier"].accuracy == pytest.approx(0.0)
    assert summary.by_mode["llm_verifier"].accuracy == pytest.approx(0.5)

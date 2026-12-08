from __future__ import annotations

import pytest

from bench_codex.models import Question
from bench_codex.prompts import format_capsule_prompt


def test_single_question_prompt_is_verbatim() -> None:
    q = Question("bix-1-q1", "  What is the p-value?  ", "0.01", "str_verifier")
    assert format_capsule_prompt([q]) == "What is the p-value?"


def test_multi_question_prompt_has_no_format_instructions() -> None:
    qs = [
        Question("bix-1-q1", "First question?", "1", "str_verifier"),
        Question("bix-1-q2", "Second question?", "2", "str_verifier"),
    ]
    prompt = format_capsule_prompt(qs)
    assert prompt == "1. First question?\n\n2. Second question?"
    assert "json" not in prompt.lower()
    assert "format" not in prompt.lower()


def test_empty_questions_raises() -> None:
    with pytest.raises(ValueError):
        format_capsule_prompt([])

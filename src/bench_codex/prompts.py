from __future__ import annotations

from typing import Sequence

from .models import Question


def format_capsule_prompt(questions: Sequence[Question]) -> str:
    """Format a capsule's questions with zero output-format constraints or extra instructions."""
    if not questions:
        raise ValueError("Capsule must contain at least one question")
    if len(questions) == 1:
        return questions[0].question.strip()
    return "\n\n".join(f"{idx}. {q.question.strip()}" for idx, q in enumerate(questions, start=1))

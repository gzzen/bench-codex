from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

EvalMode = Literal["str_verifier", "range_verifier", "llm_verifier"]


@dataclass(frozen=True)
class EvalItem:
    question_id: str
    question: str
    ideal: str
    eval_mode: str
    predicted: str | None


@dataclass(frozen=True)
class EvalResult:
    question_id: str
    eval_mode: str
    ideal: str
    predicted: str | None
    correct: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModeSummary:
    total: int
    correct: int
    accuracy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalSummary:
    total: int
    correct: int
    accuracy: float
    by_mode: dict[str, ModeSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "by_mode": {k: v.to_dict() for k, v in self.by_mode.items()},
        }

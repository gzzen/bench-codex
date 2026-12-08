from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    ideal: str
    eval_mode: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Question:
        return cls(
            question_id=str(data["question_id"]),
            question=str(data["question"]),
            ideal=str(data["ideal"]),
            eval_mode=str(data["eval_mode"]),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CapsuleTask:
    capsule_id: str
    short_id: str
    data_archive: str
    questions: tuple[Question, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capsule_id": self.capsule_id,
            "short_id": self.short_id,
            "data_archive": self.data_archive,
            "questions": [q.to_dict() for q in self.questions],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapsuleTask:
        return cls(
            capsule_id=str(data["capsule_id"]),
            short_id=str(data["short_id"]),
            data_archive=str(data["data_archive"]),
            questions=tuple(Question.from_dict(q) for q in data["questions"]),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class AgentRunResult:
    capsule_id: str
    short_id: str
    exit_code: int
    timed_out: bool
    duration_sec: float
    final_output: str
    output_dir: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

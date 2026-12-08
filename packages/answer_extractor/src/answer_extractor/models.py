from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExtractionQuestion:
    id: str
    question: str


@dataclass(frozen=True)
class ExtractedAnswer:
    question_id: str
    answer: str | None
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

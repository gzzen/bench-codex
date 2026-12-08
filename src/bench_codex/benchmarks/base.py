from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from ..models import CapsuleTask


class BenchmarkLoader(Protocol):
    """Protocol for loading capsule-level benchmark tasks and preparing clean workspaces."""

    def load_tasks(
        self,
        capsule_ids: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CapsuleTask]: ...

    def prepare_workspace(self, task: CapsuleTask, dest_dir: Path) -> Path: ...

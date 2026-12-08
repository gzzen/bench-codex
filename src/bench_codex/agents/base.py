from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import AgentRunResult, CapsuleTask


class AgentRunner(Protocol):
    """Protocol for running an agent on a prepared capsule workspace."""

    def run(
        self,
        task: CapsuleTask,
        workspace_dir: Path,
        prompt: str,
        output_dir: Path,
    ) -> AgentRunResult: ...

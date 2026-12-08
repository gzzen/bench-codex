from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import AgentRunResult, CapsuleTask
from ..ui import ActivityCallback


class AgentRunner(Protocol):
    """Protocol for running an agent on a prepared capsule workspace."""

    def run(
        self,
        task: CapsuleTask,
        workspace_dir: Path,
        prompt: str,
        output_dir: Path,
        on_activity: ActivityCallback | None = None,
    ) -> AgentRunResult: ...

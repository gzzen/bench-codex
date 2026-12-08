from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DockerConfig:
    image: str = "bench-codex:minimal"
    memory: str = "8g"
    cpus: str = "4"
    timeout_sec: int = 1800
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalLLMConfig:
    dotenv_path: Path | None = None
    extractor_model: str | None = None
    verifier_model: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class RunConfig:
    bixbench_dir: Path = Path("../bixbench")
    runs_dir: Path = Path("runs")
    codex_bin: Path = Path.home() / ".local" / "bin" / "codex"
    codex_home: Path = Path.home() / ".codex"
    codex_profile: str = "deepseek"
    allow_web_search: bool = False
    keep_workspace: bool = False
    concurrency: int = 1
    docker: DockerConfig = field(default_factory=DockerConfig)
    eval_llm: EvalLLMConfig = field(default_factory=EvalLLMConfig)

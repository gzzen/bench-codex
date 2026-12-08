from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from ..config import DockerConfig
from ..models import AgentRunResult, CapsuleTask
from ..ui import ActivityCallback, format_codex_event


def extract_fallback_text_from_events(events_path: Path) -> str:
    """Fallback parser to recover the last assistant message text from codex --json events."""
    if not events_path.exists():
        return ""
    last_text = ""
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        # Codex JSONL event shapes: item.completed with item.type == agent_message
        item = evt.get("item")
        if isinstance(item, dict) and item.get("type") in ("agent_message", "assistant_message", "message"):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                last_text = text.strip()
            elif isinstance(item.get("content"), list):
                parts = [
                    c.get("text", "")
                    for c in item["content"]
                    if isinstance(c, dict) and isinstance(c.get("text"), str)
                ]
                joined = "\n".join(p for p in parts if p.strip()).strip()
                if joined:
                    last_text = joined
    return last_text


class CodexDockerRunner:
    """Runs `codex exec -p <profile>` inside an isolated ephemeral Docker container."""

    def __init__(
        self,
        codex_bin: Path,
        codex_home: Path,
        profile: str = "deepseek",
        docker_config: DockerConfig | None = None,
        allow_web_search: bool = False,
    ) -> None:
        self.codex_bin = Path(codex_bin).expanduser().resolve()
        self.codex_home = Path(codex_home).expanduser().resolve()
        self.profile = profile
        self.docker = docker_config or DockerConfig()
        self.allow_web_search = allow_web_search

    def _stage_isolated_home(self, stage_root: Path) -> Path:
        """Create an isolated container HOME with only the target codex profile and models.json."""
        codex_dir = stage_root / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)

        profile_src = self.codex_home / f"{self.profile}.config.toml"
        if not profile_src.exists():
            raise FileNotFoundError(
                f"Codex profile file not found: {profile_src}"
            )
        # Empty base config.toml prevents host MCP servers/plugins from leaking into Docker
        (codex_dir / "config.toml").write_text("", encoding="utf-8")
        shutil.copy2(profile_src, codex_dir / f"{self.profile}.config.toml")

        models_src = self.codex_home / "models.json"
        if models_src.exists():
            shutil.copy2(models_src, codex_dir / "models.json")

        return stage_root

    def build_docker_command(
        self,
        container_name: str,
        workspace_dir: Path,
        output_dir: Path,
        staged_home: Path,
    ) -> list[str]:
        uid = os.getuid()
        gid = os.getgid()
        codex_args = [
            "/usr/local/bin/codex",
            "exec",
            "-p",
            self.profile,
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "-o",
            "/output/last_message.md",
            "-C",
            "/workspace",
        ]
        if not self.allow_web_search:
            codex_args.extend(["-c", "features.standalone_web_search=false"])
        codex_args.append("-")

        # Run as root inside the ephemeral container so Codex can apt-get install
        # missing bioinformatics tools, while chowning outputs back to host UID:GID on exit.
        wrapper = (
            'trap \'chown -R "$HOST_UID:$HOST_GID" /output /codex-home /workspace 2>/dev/null || true\' EXIT; '
            '"$@"'
        )
        return [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            "--memory",
            self.docker.memory,
            "--cpus",
            self.docker.cpus,
            "-e",
            f"HOST_UID={uid}",
            "-e",
            f"HOST_GID={gid}",
            "-e",
            "HOME=/codex-home",
            "-e",
            "CODEX_HOME=/codex-home/.codex",
            "-v",
            f"{workspace_dir.resolve()}:/workspace:rw",
            "-v",
            f"{output_dir.resolve()}:/output:rw",
            "-v",
            f"{self.codex_bin}:/usr/local/bin/codex:ro",
            "-v",
            f"{staged_home.resolve()}:/codex-home:rw",
            "-w",
            "/workspace",
            *self.docker.extra_args,
            self.docker.image,
            "bash",
            "-c",
            wrapper,
            "_",
            *codex_args,
        ]

    def _chown_host_dirs(self, dirs: list[Path]) -> None:
        uid, gid = os.getuid(), os.getgid()
        mounts: list[str] = []
        targets: list[str] = []
        for idx, d in enumerate(dirs):
            if d.exists():
                mounts.extend(["-v", f"{d.resolve()}:/fix{idx}:rw"])
                targets.append(f"/fix{idx}")
        if not targets:
            return
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                *mounts,
                self.docker.image,
                "chown",
                "-R",
                f"{uid}:{gid}",
                *targets,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def run(
        self,
        task: CapsuleTask,
        workspace_dir: Path,
        prompt: str,
        output_dir: Path,
        on_activity: ActivityCallback | None = None,
    ) -> AgentRunResult:
        if not self.codex_bin.exists():
            raise FileNotFoundError(f"Codex binary not found: {self.codex_bin}")

        output_dir.mkdir(parents=True, exist_ok=True)
        events_path = output_dir / "events.jsonl"
        stderr_path = output_dir / "stderr.log"
        last_msg_path = output_dir / "last_message.md"

        staged_home = Path(tempfile.mkdtemp(prefix=f"bench-codex-home-{task.short_id}-"))
        container_name = f"bench-codex-{task.short_id}-{uuid.uuid4().hex[:8]}"
        start = time.monotonic()
        timed_out = False
        exit_code = -1
        error_msg: str | None = None

        try:
            self._stage_isolated_home(staged_home)
            cmd = self.build_docker_command(
                container_name=container_name,
                workspace_dir=workspace_dir,
                output_dir=output_dir,
                staged_home=staged_home,
            )
            if on_activity:
                on_activity("starting container...")

            with events_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err_f,
                )
                assert proc.stdin is not None
                assert proc.stdout is not None

                def _stream_events() -> None:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        out_f.write(raw_line)
                        out_f.flush()
                        if on_activity is None:
                            continue
                        text = raw_line.decode("utf-8", errors="replace").strip()
                        if not text:
                            continue
                        try:
                            evt = json.loads(text)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(evt, dict):
                            summary = format_codex_event(evt)
                            if summary:
                                on_activity(summary)

                reader = threading.Thread(target=_stream_events, daemon=True)
                reader.start()

                try:
                    proc.stdin.write(prompt.encode("utf-8"))
                    proc.stdin.close()
                except BrokenPipeError:
                    pass

                try:
                    exit_code = proc.wait(timeout=self.docker.timeout_sec)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    error_msg = f"Timed out after {self.docker.timeout_sec}s"
                    subprocess.run(
                        ["docker", "rm", "-f", container_name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                    proc.kill()
                    proc.wait()
                    exit_code = 124
                    # Container was force-killed before EXIT trap ran; reclaim host ownership
                    self._chown_host_dirs([output_dir, workspace_dir, staged_home])
                finally:
                    reader.join(timeout=5.0)
        finally:
            shutil.rmtree(staged_home, ignore_errors=True)

        duration = round(time.monotonic() - start, 2)
        final_output = ""
        if last_msg_path.exists():
            final_output = last_msg_path.read_text(encoding="utf-8", errors="replace").strip()
        if not final_output:
            final_output = extract_fallback_text_from_events(events_path)
            if final_output:
                last_msg_path.write_text(final_output + "\n", encoding="utf-8")

        if exit_code != 0 and error_msg is None:
            error_msg = f"Container exited with code {exit_code}"

        result = AgentRunResult(
            capsule_id=task.capsule_id,
            short_id=task.short_id,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_sec=duration,
            final_output=final_output,
            output_dir=str(output_dir),
            error=error_msg,
        )
        (output_dir / "run_meta.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result

from __future__ import annotations

import json
from pathlib import Path

from bench_codex.agents.codex_docker import (
    CodexDockerRunner,
    extract_fallback_text_from_events,
)
from bench_codex.config import DockerConfig


def test_stage_isolated_home_and_docker_command(tmp_path: Path) -> None:
    fake_bin = tmp_path / "codex"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    host_codex_home = tmp_path / "host_codex"
    host_codex_home.mkdir()
    (host_codex_home / "config.toml").write_text("[mcp_servers.host_only]\n", encoding="utf-8")
    (host_codex_home / "deepseek.config.toml").write_text('model = "deepseek-flash"\n', encoding="utf-8")
    (host_codex_home / "models.json").write_text('{"models": []}\n', encoding="utf-8")

    runner = CodexDockerRunner(
        codex_bin=fake_bin,
        codex_home=host_codex_home,
        profile="deepseek",
        docker_config=DockerConfig(image="bench-codex:minimal", memory="4g", cpus="2"),
        allow_web_search=False,
    )

    staged = tmp_path / "staged"
    runner._stage_isolated_home(staged)
    assert (staged / ".codex" / "config.toml").read_text(encoding="utf-8") == ""
    assert (staged / ".codex" / "deepseek.config.toml").read_text(encoding="utf-8") == 'model = "deepseek-flash"\n'
    assert (staged / ".codex" / "models.json").exists()

    ws = tmp_path / "ws"
    out = tmp_path / "out"
    ws.mkdir()
    out.mkdir()
    cmd = runner.build_docker_command("test-c", ws, out, staged)

    assert "docker" == cmd[0]
    assert "-p" in cmd and cmd[cmd.index("-p") + 1] == "deepseek"
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert "--ephemeral" in cmd
    assert "features.standalone_web_search=false" in cmd
    assert cmd[-1] == "-"


def test_allow_web_search_omits_disable_override(tmp_path: Path) -> None:
    fake_bin = tmp_path / "codex"
    fake_bin.write_text("", encoding="utf-8")
    runner = CodexDockerRunner(
        codex_bin=fake_bin,
        codex_home=tmp_path,
        profile="deepseek",
        allow_web_search=True,
    )
    cmd = runner.build_docker_command("c", tmp_path, tmp_path, tmp_path)
    assert "features.standalone_web_search=false" not in cmd


def test_extract_fallback_text_from_events(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    lines = [
        json.dumps({"type": "thread.started"}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "First draft"}}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Final answer: 42"}}),
    ]
    events.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert extract_fallback_text_from_events(events) == "Final answer: 42"

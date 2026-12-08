from __future__ import annotations

import io

from bench_codex.models import AgentRunResult, CapsuleTask, Question
from bench_codex.ui import RunMonitor, format_codex_event


def test_format_codex_event_shapes() -> None:
    assert format_codex_event({"type": "thread.started"}) == "session started"
    assert format_codex_event({"type": "turn.started"}) == "thinking..."
    assert (
        format_codex_event(
            {
                "type": "item.started",
                "item": {
                    "type": "command_execution",
                    "command": "/usr/bin/bash -c 'apt-get install -y mafft'",
                },
            }
        )
        == "$ apt-get install -y mafft"
    )
    assert (
        format_codex_event(
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "/bin/bash -c 'ls -la'",
                    "exit_code": 0,
                },
            }
        )
        == "$ ls -la (exit=0)"
    )
    assert (
        format_codex_event(
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Line 1\n  Line 2"},
            }
        )
        == "agent: Line 1 Line 2"
    )
    assert (
        format_codex_event(
            {
                "type": "item.completed",
                "item": {
                    "type": "error",
                    "message": "Codex is ignoring 1 unrecognized configuration setting.",
                },
            }
        )
        is None
    )
    assert (
        format_codex_event(
            {
                "type": "item.completed",
                "item": {"type": "error", "message": "API rate limit exceeded"},
            }
        )
        == "error: API rate limit exceeded"
    )


def test_run_monitor_streams_single_overwriting_line() -> None:
    buf = io.StringIO()
    task = CapsuleTask(
        capsule_id="uuid-57",
        short_id="bix-57",
        data_archive="c.zip",
        questions=(
            Question("bix-57-q1", "What is the gap percentage?", "12%", "llm_verifier"),
        ),
    )

    with RunMonitor(stream=buf, is_tty=True, width=60, tick_interval=0) as monitor:
        monitor.on_capsule_start(task)
        monitor.on_activity("bix-57", "$ ls -la")
        monitor.on_activity("bix-57", "agent: " + "x" * 120)
        monitor.on_capsule_finish(
            task,
            AgentRunResult(
                capsule_id="uuid-57",
                short_id="bix-57",
                exit_code=0,
                timed_out=False,
                duration_sec=80.0,
                final_output="done",
                output_dir="/tmp/out",
            ),
        )

    out = buf.getvalue()
    assert "What is the gap percentage?" not in out
    assert "\r\033[2K[bix-57 | 00:00] $ ls -la" in out
    assert "…" in out
    assert "\r\033[2K[bix-57 | 01:20] Done: exit=0, output_chars=4\n" in out


def test_run_monitor_non_tty_avoids_ansi_escapes() -> None:
    buf = io.StringIO()
    task = CapsuleTask(
        capsule_id="uuid-1",
        short_id="bix-1",
        data_archive="c.zip",
        questions=(Question("bix-1-q1", "What is padj?", "0.0002", "str_verifier"),),
    )
    with RunMonitor(stream=buf, is_tty=False, tick_interval=0) as monitor:
        monitor.on_capsule_start(task)
        monitor.on_activity("bix-1", "$ Rscript run.R")
        monitor.on_capsule_finish(
            task,
            AgentRunResult(
                capsule_id="uuid-1",
                short_id="bix-1",
                exit_code=0,
                timed_out=False,
                duration_sec=80.0,
                final_output="0.0002",
                output_dir="/tmp/out",
            ),
        )

    out = buf.getvalue()
    assert "\033[" not in out
    assert "[bix-1] started\n" in out
    assert "[bix-1 | 01:20] Done: exit=0, output_chars=6\n" in out

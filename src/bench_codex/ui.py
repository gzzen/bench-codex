from __future__ import annotations

import re
import shutil
import sys
import threading
import time
from typing import Any, Callable, TextIO

from .models import AgentRunResult, CapsuleTask

ActivityCallback = Callable[[str], None]

_BASH_WRAPPER_RE = re.compile(r"^(?:/usr)?/bin/(?:ba)?sh\s+-l?c\s+")


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _clean_command(command: str) -> str:
    cmd = command.strip()
    cmd = _BASH_WRAPPER_RE.sub("", cmd)
    if len(cmd) >= 2 and cmd[0] == cmd[-1] and cmd[0] in ("'", '"'):
        cmd = cmd[1:-1]
    return _collapse(cmd)


def format_codex_event(event: dict[str, Any]) -> str | None:
    """Convert a single `codex exec --json` event into a short one-line activity string."""
    etype = event.get("type")
    if etype == "thread.started":
        return "session started"
    if etype == "turn.started":
        return "thinking..."
    if etype == "turn.completed":
        return "turn completed"

    item = event.get("item")
    if not isinstance(item, dict):
        return None

    itype = item.get("type")
    if itype == "command_execution":
        cmd = _clean_command(str(item.get("command") or ""))
        if not cmd:
            return None
        if etype == "item.started":
            return f"$ {cmd}"
        if etype == "item.completed":
            code = item.get("exit_code")
            suffix = f" (exit={code})" if code is not None else ""
            return f"$ {cmd}{suffix}"
        return None

    if itype in ("agent_message", "assistant_message", "message"):
        text = item.get("text")
        if not isinstance(text, str) and isinstance(item.get("content"), list):
            text = " ".join(
                c.get("text", "")
                for c in item["content"]
                if isinstance(c, dict) and isinstance(c.get("text"), str)
            )
        if isinstance(text, str) and text.strip():
            return f"agent: {_collapse(text)}"
        return None

    if itype == "reasoning":
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            return f"reasoning: {_collapse(text)}"
        return "reasoning..."

    if itype in ("mcp_tool_call", "function_call"):
        name = item.get("tool") or item.get("name") or "tool"
        return f"tool: {name}"

    if itype == "file_change":
        changes = item.get("changes")
        if isinstance(changes, list) and changes:
            first = changes[0]
            if isinstance(first, dict) and first.get("path"):
                return f"edited: {first['path']}"
        return "editing files..."

    if itype == "error":
        msg = _collapse(str(item.get("message") or ""))
        if not msg or msg.startswith("Codex is ignoring"):
            return None
        return f"error: {msg}"

    return None


def _truncate(text: str, max_width: int) -> str:
    if max_width <= 3:
        return text[:max_width]
    if len(text) <= max_width:
        return text
    return text[: max_width - 1] + "…"


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


class RunMonitor:
    """Minimal CLI monitor streaming a single overwriting line: `[bix-1 | 01:20] <activity>`."""

    def __init__(
        self,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        width: int | None = None,
        tick_interval: float = 1.0,
    ) -> None:
        self._stream = stream or sys.stdout
        self._is_tty = (
            is_tty
            if is_tty is not None
            else bool(getattr(self._stream, "isatty", lambda: False)())
        )
        self._fixed_width = width
        self._tick_interval = tick_interval
        self._lock = threading.Lock()
        self._start_times: dict[str, float] = {}
        self._active_id: str | None = None
        self._active_msg: str = ""
        self._has_live_line = False
        self._stop_event = threading.Event()
        self._ticker: threading.Thread | None = None

    def _columns(self) -> int:
        if self._fixed_width is not None:
            return self._fixed_width
        return shutil.get_terminal_size(fallback=(100, 24)).columns

    def _clear_live_line_locked(self) -> None:
        if self._is_tty and self._has_live_line:
            self._stream.write("\r\033[2K")
            self._stream.flush()
            self._has_live_line = False

    def _render_live_line_locked(self) -> None:
        if not self._is_tty or self._active_id is None:
            return
        started = self._start_times.get(self._active_id, time.monotonic())
        elapsed = _format_elapsed(time.monotonic() - started)
        line = _truncate(
            f"[{self._active_id} | {elapsed}] {self._active_msg}",
            max(20, self._columns() - 1),
        )
        self._stream.write(f"\r\033[2K{line}")
        self._stream.flush()
        self._has_live_line = True

    def _start_ticker_locked(self) -> None:
        if not self._is_tty or self._tick_interval <= 0:
            return
        if self._ticker is not None and self._ticker.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self._tick_interval):
                with self._lock:
                    if self._active_id is None:
                        break
                    self._render_live_line_locked()

        self._ticker = threading.Thread(target=_loop, daemon=True)
        self._ticker.start()

    def on_capsule_start(self, task: CapsuleTask) -> None:
        with self._lock:
            self._start_times[task.short_id] = time.monotonic()
            self._active_id = task.short_id
            self._active_msg = "preparing workspace..."

            if self._is_tty:
                self._render_live_line_locked()
                self._start_ticker_locked()
            else:
                self._stream.write(f"[{task.short_id}] started\n")
                self._stream.flush()

    def on_activity(self, short_id: str, message: str) -> None:
        clean = _collapse(message)
        if not clean:
            return
        with self._lock:
            self._active_id = short_id
            self._active_msg = clean
            self._render_live_line_locked()

    def on_capsule_finish(self, task: CapsuleTask, result: AgentRunResult) -> None:
        with self._lock:
            self._clear_live_line_locked()
            elapsed = _format_elapsed(result.duration_sec)
            self._start_times.pop(task.short_id, None)
            if self._active_id == task.short_id:
                self._active_id = next(iter(self._start_times), None)
                if self._active_id is None:
                    self._active_msg = ""

            status = "TIMEOUT" if result.timed_out else f"exit={result.exit_code}"
            self._stream.write(
                f"[{task.short_id} | {elapsed}] Done: {status}, output_chars={len(result.final_output)}\n"
            )
            self._stream.flush()
            if self._active_id is not None:
                self._render_live_line_locked()

    def close(self) -> None:
        self._stop_event.set()
        ticker = self._ticker
        if ticker is not None and ticker.is_alive():
            ticker.join(timeout=1.0)
        with self._lock:
            self._clear_live_line_locked()
            self._active_id = None
            self._start_times.clear()

    def __enter__(self) -> RunMonitor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

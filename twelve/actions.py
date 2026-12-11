from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .config import Settings
from .sandbox import Sandbox, SandboxError


class ActionExecutor:
    """Sandboxed primitive executor with a per-session budget and JSONL audit log."""

    def __init__(self, settings: Settings, sandbox: Sandbox, keep_log_lines: int = 200) -> None:
        self.settings = settings
        self.sandbox = sandbox
        self.log_path = settings.log_dir / "actions.jsonl"
        self._lock = threading.RLock()
        self._count = 0
        self._recent: deque[dict[str, Any]] = deque(maxlen=keep_log_lines)
        self.settings.ensure_dirs()
        self._load_recent()

    def _load_recent(self) -> None:
        if not self.log_path.exists():
            return
        try:
            with self.log_path.open("r", encoding="utf-8") as handle:
                lines = deque(handle, maxlen=self._recent.maxlen)
        except OSError:
            return
        for line in lines:
            try:
                self._recent.append(json.loads(line))
            except ValueError:
                continue

    def reset_budget(self) -> None:
        with self._lock:
            self._count = 0

    def budget(self) -> dict[str, int]:
        with self._lock:
            return {
                "used": self._count,
                "limit": self.settings.action_budget,
                "remaining": max(0, self.settings.action_budget - self._count),
            }

    def execute(self, action: str, target: str, modifier: dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        with self._lock:
            if self._count >= self.settings.action_budget:
                raise SandboxError("action budget exhausted; rescan to reset")
            self._count += 1
        try:
            result = self.sandbox.run(action, target, modifier)
            result["ok"] = True
        except Exception as exc:
            result = {
                "ok": False,
                "action": action,
                "target": target,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
            self._append_log(result)
            return result
        self._append_log(result)
        return result

    def _append_log(self, result: dict[str, Any]) -> None:
        entry = {
            "ts": time.time(),
            "action": result.get("action"),
            "target": result.get("target") or (result.get("path") if result.get("action") != "exec" else None),
            "ok": result.get("ok"),
            "elapsed_ms": result.get("elapsed_ms"),
            "error": result.get("error"),
            "summary": _summarize(result),
        }
        try:
            with self._lock:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self._recent.append(entry)
        except OSError:
            pass

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        return items[-limit:][::-1]


def _summarize(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("ok"):
        return {"error": result.get("error")}
    action = result.get("action")
    if action == "read":
        return {
            "bytes": result.get("bytes"),
            "truncated": result.get("truncated"),
        }
    if action == "list":
        return {"count": result.get("count")}
    if action == "stat":
        return {
            "type": result.get("type"),
            "size": result.get("size"),
            "mode": result.get("mode"),
        }
    if action == "write":
        return {
            "bytes": result.get("bytes"),
            "created": result.get("created"),
            "append": result.get("append"),
            "sha1": result.get("sha1"),
        }
    if action == "exec":
        return {
            "returncode": result.get("returncode"),
            "timed_out": result.get("timed_out"),
            "truncated": result.get("truncated"),
        }
    if action == "hash":
        return {
            "sha256": result.get("sha256"),
            "bytes": result.get("bytes"),
        }
    if action == "search":
        return {
            "count": result.get("count"),
            "files_scanned": result.get("files_scanned"),
            "truncated": result.get("truncated"),
        }
    from .primitives import summary as primitive_summary

    return primitive_summary(action, result)

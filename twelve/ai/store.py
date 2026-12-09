from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..config import Settings


class AIStore:
    """Single static AI snapshot.

    Phase 1 deliberately has no backup/version history. The expert system
    overwrites one atomically written snapshot under `.twelve/ai/current.json`.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = settings.runtime_dir / "ai"
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "current.json"
        self._lock = threading.RLock()
        self._cached: dict[str, Any] | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(payload, dict):
            self._cached = payload

    def save(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            payload = dict(snapshot)
            payload.setdefault("created_at", time.time())
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
            self._cached = payload
            return payload

    def get(self) -> dict[str, Any] | None:
        with self._lock:
            if self._cached is None:
                self._load()
            return self._cached

    def clear(self) -> None:
        with self._lock:
            self._cached = None
            try:
                self.path.unlink()
            except OSError:
                pass

    @property
    def exists(self) -> bool:
        return self.path.exists()

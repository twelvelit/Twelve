from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .config import Settings
from .model import Graph


class StateStore:
    """Small persistent store for the current graph and named snapshots."""

    def __init__(self, settings: Settings, keep: int = 30) -> None:
        self.settings = settings
        self.keep = keep
        self.settings.ensure_dirs()
        self._lock = threading.RLock()
        self._graph = Graph()
        self._snapshot_id: str | None = None
        self._current_path = self.settings.runtime_dir / "current.json"
        self._load_current()

    def _load_current(self) -> None:
        if not self._current_path.exists():
            return
        try:
            payload = json.loads(self._current_path.read_text(encoding="utf-8"))
            self._graph = Graph.from_dict(payload)
            self._snapshot_id = payload.get("metadata", {}).get("snapshot_id")
        except (OSError, ValueError, KeyError, TypeError):
            self._graph = Graph()
            self._snapshot_id = None

    def set_graph(self, graph: Graph) -> dict[str, Any]:
        with self._lock:
            self._graph = graph
            snapshot_id = self._new_snapshot_id()
            graph.metadata["snapshot_id"] = snapshot_id
            graph.metadata["snapshot_at"] = time.time()
            payload = graph.to_dict()
            self._write_json(self._current_path, payload)
            self._write_json(self.settings.snapshot_dir / f"{snapshot_id}.json", payload)
            self._snapshot_id = snapshot_id
            self._trim_snapshots()
            return self.summary()

    def current(self) -> dict[str, Any]:
        with self._lock:
            return self._graph.to_dict()

    def current_graph(self) -> Graph:
        with self._lock:
            return self._graph

    def summary(self) -> dict[str, Any]:
        with self._lock:
            stats = self._graph.stats()
            metadata = dict(self._graph.metadata)
            return {
                "snapshot_id": self._snapshot_id,
                "stats": stats,
                "metadata": metadata,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot_id = self._new_snapshot_id()
            self._graph.metadata["snapshot_id"] = snapshot_id
            self._graph.metadata["snapshot_at"] = time.time()
            payload = self._graph.to_dict()
            self._write_json(self._current_path, payload)
            self._write_json(self.settings.snapshot_dir / f"{snapshot_id}.json", payload)
            self._snapshot_id = snapshot_id
            self._trim_snapshots()
            return self.summary()

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            result: list[dict[str, Any]] = []
            for path in sorted(self.settings.snapshot_dir.glob("*.json")):
                try:
                    stat = path.stat()
                    result.append(
                        {
                            "id": path.stem,
                            "size": stat.st_size,
                            "mtime": stat.st_mtime,
                        }
                    )
                except OSError:
                    continue
            result.sort(key=lambda item: item["mtime"], reverse=True)
            return result

    def load_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        if not snapshot_id or "/" in snapshot_id or "\\" in snapshot_id:
            raise ValueError("invalid snapshot id")
        path = self.settings.snapshot_dir / f"{snapshot_id}.json"
        if not path.exists():
            raise FileNotFoundError(snapshot_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload

    def _new_snapshot_id(self) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        millis = int((time.time() % 1) * 1000)
        return f"snap_{stamp}_{millis:03d}"

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def _trim_snapshots(self) -> None:
        def mtime(path: Path) -> float:
            try:
                return path.stat().st_mtime
            except OSError:
                return 0.0

        files = sorted(
            self.settings.snapshot_dir.glob("*.json"),
            key=mtime,
            reverse=True,
        )
        for path in files[self.keep :]:
            try:
                path.unlink()
            except OSError:
                pass

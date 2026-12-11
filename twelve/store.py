from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .config import Settings
from .delta import compare_graphs, delta_summary
from .model import Graph


class StateStore:
    """Small persistent store for graphs, snapshots and semantic deltas."""

    def __init__(self, settings: Settings, keep: int = 30) -> None:
        self.settings = settings
        self.keep = keep
        self.settings.ensure_dirs()
        self._lock = threading.RLock()
        self._graph = Graph()
        self._snapshot_id: str | None = None
        self._current_path = self.settings.runtime_dir / "current.json"
        self.delta_dir = Path(settings.delta_dir)
        self.delta_dir.mkdir(parents=True, exist_ok=True)
        self._last_delta: dict[str, Any] | None = None
        self._version = 0
        self._load_current()
        if not self._version:
            self._version = self._normalise_delta_versions()

    def _load_current(self) -> None:
        if not self._current_path.exists():
            return
        try:
            payload = json.loads(self._current_path.read_text(encoding="utf-8"))
            self._graph = Graph.from_dict(payload)
            self._snapshot_id = payload.get("metadata", {}).get("snapshot_id")
            last = payload.get("metadata", {}).get("last_delta")
            if isinstance(last, dict):
                self._last_delta = last
            version = payload.get("metadata", {}).get("version")
            if version is not None:
                self._version = max(0, int(version))
        except (OSError, ValueError, KeyError, TypeError):
            self._graph = Graph()
            self._snapshot_id = None

    def set_graph(self, graph: Graph) -> dict[str, Any]:
        with self._lock:
            previous = self._graph
            previous_id = self._snapshot_id
            snapshot_id = self._new_snapshot_id()
            version = self._version + 1
            initial = not previous.nodes and not previous.edges
            delta = compare_graphs(
                previous,
                graph,
                from_snapshot=previous_id,
                to_snapshot=snapshot_id,
                initial=initial,
            )
            delta["version"] = version
            delta["parent_snapshot"] = previous_id
            summary = delta_summary(delta)
            self._save_delta(delta)
            graph.metadata["snapshot_id"] = snapshot_id
            graph.metadata["snapshot_at"] = time.time()
            graph.metadata["version"] = version
            graph.metadata["parent_snapshot"] = previous_id
            graph.metadata["delta_id"] = delta["id"]
            graph.metadata["last_delta"] = summary
            graph.metadata["delta_count"] = self._delta_count()
            self._graph = graph
            self._snapshot_id = snapshot_id
            self._version = version
            self._last_delta = summary
            payload = graph.to_dict()
            self._write_json(self._current_path, payload)
            self._write_json(self.settings.snapshot_dir / f"{snapshot_id}.json", payload)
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
                "version": self._version,
                "delta_count": self._delta_count(),
                "last_delta": self._last_delta,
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

    # ------------------------------------------------------------------ deltas
    def list_deltas(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(160, int(limit)))
        with self._lock:
            files = sorted(
                self.delta_dir.glob("*.json"),
                key=lambda path: _mtime(path),
                reverse=True,
            )
            result: list[dict[str, Any]] = []
            for path in files[:limit]:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                result.append(delta_summary(payload, max_ids=32))
            return result

    def load_delta(self, delta_id: str) -> dict[str, Any]:
        if not delta_id or "/" in delta_id or "\\" in delta_id:
            raise ValueError("invalid delta id")
        path = self.delta_dir / f"{delta_id}.json"
        if not path.exists():
            raise FileNotFoundError(delta_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def list_versions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the version chain in chronological order (oldest first)."""
        limit = max(1, min(160, int(limit)))
        with self._lock:
            rows: list[dict[str, Any]] = []
            for path in self.delta_dir.glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                rows.append(delta_summary(payload, max_ids=16))
            rows.sort(
                key=lambda row: (
                    int(row.get("version", 0) or 0),
                    float(row.get("created_at", 0.0) or 0.0),
                )
            )
            return rows[-limit:]

    def recent_deltas(self, limit: int = 20, include_initial: bool = False) -> list[dict[str, Any]]:
        limit = max(1, min(160, int(limit)))
        with self._lock:
            files = sorted(
                self.delta_dir.glob("*.json"),
                key=lambda path: _mtime(path),
                reverse=True,
            )
            result: list[dict[str, Any]] = []
            for path in files:
                if len(result) >= limit:
                    break
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                if payload.get("initial") and not include_initial:
                    continue
                result.append(payload)
            return result

    def _save_delta(self, delta: dict[str, Any]) -> None:
        try:
            self._write_json(self.delta_dir / f"{delta['id']}.json", delta)
            self._trim_deltas()
        except OSError:
            pass

    def _delta_count(self) -> int:
        try:
            return sum(1 for _ in self.delta_dir.glob("*.json"))
        except OSError:
            return 0

    def _normalise_delta_versions(self) -> int:
        """Backfill version numbers for deltas written before the chain existed."""
        try:
            files = list(self.delta_dir.glob("*.json"))
        except OSError:
            return 0
        rows: list[tuple[Path, dict[str, Any]]] = []
        needs_backfill = False
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            rows.append((path, payload))
            if int(payload.get("version", 0) or 0) <= 0:
                needs_backfill = True
        if not rows:
            return 0
        if not needs_backfill:
            return max(int(payload.get("version", 0) or 0) for _, payload in rows)
        rows.sort(key=lambda item: float(item[1].get("created_at", 0.0) or 0.0))
        for index, (path, payload) in enumerate(rows, start=1):
            if int(payload.get("version", 0) or 0) == index:
                continue
            payload["version"] = index
            try:
                self._write_json(path, payload)
            except OSError:
                pass
        return len(rows)

    def _trim_deltas(self) -> None:
        keep = max(1, int(getattr(self.settings, "max_graph_deltas", 160)))
        files = sorted(
            self.delta_dir.glob("*.json"),
            key=lambda path: _mtime(path),
            reverse=True,
        )
        for path in files[keep:]:
            try:
                path.unlink()
            except OSError:
                pass

    def _new_snapshot_id(self) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        millis = int((time.time() % 1) * 1000)
        base = f"snap_{stamp}_{millis:03d}"
        candidate = base
        suffix = 1
        # Rapid scans can land in the same millisecond. Never let a snapshot
        # overwrite an earlier version: the version chain and bisection depend
        # on one immutable file per snapshot id.
        while (self.settings.snapshot_dir / f"{candidate}.json").exists():
            candidate = f"{base}_{suffix:02d}"
            suffix += 1
        return candidate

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


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0

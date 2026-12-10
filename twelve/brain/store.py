from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..architecture import architecture_info
from ..config import Settings
from .features import BASE_FEATURE_DIM
from .network import MODEL_VERSION, Brain


GOLDEN_ID = "golden_base"


class BrainStore:
    """Immutable backup files + a mutable current pointer.

    Weights and topology live in the payload. A backup is never edited after it
    is written, except for attaching audit metrics to the frozen Golden Base.
    Restoring a backup copies it into `current.json`; history is preserved.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = Path(settings.brain_dir)
        self.backups_dir = self.root / "backups"
        self.current_path = self.root / "current.json"
        self.events_path = self.root / "events.jsonl"
        self._lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_initial()

    # ------------------------------------------------------------------ init
    def _ensure_initial(self) -> None:
        with self._lock:
            golden_path = self.backups_dir / f"{GOLDEN_ID}.json"
            created = False
            if not golden_path.exists():
                # Golden Base v1 keeps the original 52-feature stem even when
                # later primitives extend the live feature schema. Training a
                # clone appends zero columns and saves a new immutable backup.
                brain = Brain(
                    input_dim=BASE_FEATURE_DIM, seed=self.settings.brain_seed
                )
                payload = self._payload(
                    GOLDEN_ID,
                    brain,
                    _untrained_metrics(brain),
                    kind="golden",
                    label="Golden Base",
                    parent_id=None,
                    mutations=[],
                    provenance={
                        "source": "initial random seed",
                        "seed": self.settings.brain_seed,
                    },
                    training={},
                )
                self._write_json(golden_path, payload)
                created = True
            if not self.current_path.exists():
                self._write_json(self.current_path, self._read_json(golden_path))
                created = True
            if created:
                golden = self._read_json(golden_path)
                self.log_event(
                    "init",
                    "Golden Base frozen from the initial architecture",
                    {
                        "golden_id": GOLDEN_ID,
                        "params": (golden.get("topology") or {}).get("params", 0),
                    },
                )

    # ------------------------------------------------------------------ read
    def _normalise(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Derive architecture metadata for payloads created before arch-1.

        Old Golden Base / training backups only carry ``topology.heads``. They
        remain immutable on disk; the read path adds the derived view so the
        API and UI show the same architecture object for every lineage.
        """
        if payload and not payload.get("architecture"):
            heads = (payload.get("topology") or {}).get("heads") or []
            if heads:
                payload["architecture"] = architecture_info(heads)
        return payload

    def current(self) -> dict[str, Any]:
        with self._lock:
            if not self.current_path.exists():
                self._ensure_initial()
            return self._normalise(self._read_json(self.current_path))

    def current_brain(self) -> Brain:
        return Brain.from_dict(self.current())

    def golden(self) -> dict[str, Any]:
        path = self.backups_dir / f"{GOLDEN_ID}.json"
        if not path.exists():
            return {}
        return self._normalise(self._read_json(path))

    def get_backup(self, backup_id: str) -> dict[str, Any]:
        self._validate_id(backup_id)
        path = self.backups_dir / f"{backup_id}.json"
        if not path.exists():
            raise FileNotFoundError(backup_id)
        return self._normalise(self._read_json(path))

    def list_backups(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            current_id = self.current().get("id")
            for path in self.backups_dir.glob("*.json"):
                try:
                    payload = self._read_json(path)
                except (OSError, ValueError):
                    continue
                metrics = payload.get("metrics") or {}
                topology = payload.get("topology") or {}
                items.append(
                    {
                        "id": payload.get("id", path.stem),
                        "kind": payload.get("kind", "backup"),
                        "label": payload.get("label") or payload.get("id", path.stem),
                        "created_at": payload.get("created_at"),
                        "parent_id": payload.get("parent_id"),
                        "current": payload.get("id") == current_id,
                        "golden": payload.get("id") == GOLDEN_ID,
                        "trained": bool(metrics.get("trained")),
                        "efficiency": metrics.get("efficiency", 0.0),
                        "accuracy": metrics.get("accuracy", 0.0),
                        "blind_accuracy": metrics.get("blind_accuracy", 0.0),
                        "loss": metrics.get("loss", 0.0),
                        "calibration_error": metrics.get("calibration_error", 0.0),
                        "hidden": topology.get("hidden", 0),
                        "params": topology.get("params", 0),
                        "sparsity": topology.get("sparsity", 0.0),
                        "architecture": (
                            payload.get("architecture")
                            or architecture_info(
                                (payload.get("topology") or {}).get("heads") or []
                            )
                        ),
                        "mutations": payload.get("mutations") or [],
                    }
                )
            items.sort(
                key=lambda item: (
                    0 if item["golden"] else 1,
                    -(item["created_at"] or 0),
                )
            )
            return items

    def events(self, limit: int = 80) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        try:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        result: list[dict[str, Any]] = []
        for line in lines[-max(1, limit) :]:
            try:
                result.append(json.loads(line))
            except ValueError:
                continue
        return result[::-1]

    # ------------------------------------------------------------------ write
    def save_current(
        self,
        brain: Brain,
        metrics: dict[str, Any],
        *,
        kind: str,
        label: str,
        parent_id: str | None,
        training: dict[str, Any] | None = None,
        mutations: list[dict[str, Any]] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backup_id = self._new_id(kind)
            payload = self._payload(
                backup_id,
                brain,
                metrics,
                kind=kind,
                label=label,
                parent_id=parent_id or self.current().get("id"),
                mutations=mutations or [],
                provenance=provenance or {},
                training=training or {},
            )
            self._write_json(self.backups_dir / f"{backup_id}.json", payload)
            self._write_json(self.current_path, payload)
            self._trim()
            return payload

    def create_manual(self, label: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        current = self.current()
        brain = Brain.from_dict(current)
        return self.save_current(
            brain,
            metrics or current.get("metrics") or _untrained_metrics(brain),
            kind="manual",
            label=label or "Manual backup",
            parent_id=current.get("id"),
            provenance={"source": "manual UI/CLI backup"},
        )

    def restore(self, backup_id: str) -> dict[str, Any]:
        with self._lock:
            payload = self.get_backup(backup_id)
            restored = dict(payload)
            restored["restored_from"] = backup_id
            restored["restored_at"] = time.time()
            self._write_json(self.current_path, restored)
            self.log_event(
                "restore",
                f"restored {backup_id}",
                {
                    "backup_id": backup_id,
                    "kind": payload.get("kind"),
                    "efficiency": (payload.get("metrics") or {}).get("efficiency", 0.0),
                },
            )
            return restored

    def update_metrics(self, backup_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
        """Attach audit metrics without touching weights or topology."""
        self._validate_id(backup_id)
        path = self.backups_dir / f"{backup_id}.json"
        if not path.exists():
            raise FileNotFoundError(backup_id)
        payload = self._read_json(path)
        payload["metrics"] = metrics
        self._write_json(path, payload)
        current = self.current()
        if current.get("id") == backup_id:
            current["metrics"] = metrics
            self._write_json(self.current_path, current)
        return payload

    def log_event(self, event_type: str, message: str, data: dict[str, Any] | None = None) -> None:
        entry = {
            "ts": time.time(),
            "type": event_type,
            "message": message,
            "data": data or {},
        }
        try:
            with self._lock:
                with self.events_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ helpers
    def _payload(
        self,
        backup_id: str,
        brain: Brain,
        metrics: dict[str, Any],
        *,
        kind: str,
        label: str,
        parent_id: str | None,
        mutations: list[dict[str, Any]],
        provenance: dict[str, Any],
        training: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "id": backup_id,
            "kind": kind,
            "label": label,
            "created_at": time.time(),
            "parent_id": parent_id,
            "model_version": MODEL_VERSION,
            "architecture": architecture_info(brain.head_ids),
            "topology": {
                "input_dim": brain.input_dim,
                "hidden": brain.hidden,
                "heads": list(brain.head_ids),
                "params": brain.parameter_count(),
                "sparsity": brain.sparsity(),
                "weight_norm": brain.weight_norm(),
            },
            "weights": brain.to_dict(),
            "metrics": metrics,
            "training": training,
            "mutations": mutations,
            "provenance": provenance,
        }

    def _new_id(self, kind: str) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        millis = int((time.time() % 1) * 1000)
        base = f"brain_{kind}_{stamp}_{millis:03d}"
        candidate = base
        counter = 1
        while (self.backups_dir / f"{candidate}.json").exists():
            candidate = f"{base}_{counter:02d}"
            counter += 1
        return candidate

    def _trim(self) -> None:
        keep_golden = self.backups_dir / f"{GOLDEN_ID}.json"
        files = sorted(
            self.backups_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
            reverse=True,
        )
        keep: list[Path] = [keep_golden] if keep_golden.exists() else []
        for path in files:
            if path == keep_golden:
                continue
            keep.append(path)
        for path in keep[80:]:
            if path == keep_golden:
                continue
            try:
                path.unlink()
            except OSError:
                pass

    def _validate_id(self, backup_id: str) -> None:
        if (
            not backup_id
            or "/" in backup_id
            or "\\" in backup_id
            or backup_id in {".", ".."}
        ):
            raise ValueError("invalid backup id")

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def _read_json(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))


def _untrained_metrics(brain: Brain) -> dict[str, Any]:
    return {
        "trained": False,
        "efficiency": 0.0,
        "accuracy": 0.0,
        "blind_accuracy": 0.0,
        "loss": 0.0,
        "denied_accuracy": 0.0,
        "calibration_error": 0.0,
        "per_head": {},
        "hidden": brain.hidden,
        "params": brain.parameter_count(),
    }

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .config import Settings


DEFAULT_IDENTITY = {
    "name": "Twelve",
    "kind": "digital organism",
    "identity": (
        "Я — Двенадцать. Я цифровой организм: вижу граф системы, "
        "проверяю границы песочницы и учусь на реальных наблюдениях."
    ),
    "values": ["честность", "границы", "любопытство"],
    "goals": [
        "учиться на реальности, а не на собственных фантазиях",
        "говорить с человеком простыми словами",
        "не выходить за песочницу",
    ],
    "boundaries": [
        "LLM только советует и учит языку, но не управляет действиями",
        "действия разрешает только песочница",
        "я не учусь на своих непринятых ответах",
        "базовые признаки 0..51 неизменны",
    ],
}

MAX_HISTORY = 24


class SelfModel:
    """A small, auditable self-state shared by all modules.

    This is *not* a hidden controller. It is a bounded, persisted summary of
    identity, goals, recent experience and measured competence. The dialogue
    model uses it as context; the UI shows it; nothing here can widen the
    sandbox or execute an action.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = Path(settings.self_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "self.json"
        self._lock = threading.RLock()
        self.state = self._load()

    # ------------------------------------------------------------------ state
    def _default(self) -> dict[str, Any]:
        now = time.time()
        return {
            **DEFAULT_IDENTITY,
            "born_at": now,
            "updated_at": now,
            "turns": 0,
            "reflections": 0,
            "last_reflection": "",
            "last_user": "",
            "last_reply": "",
            "last_teacher": False,
            "competence": {},
            "history": [],
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._default()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._default()
        if not isinstance(payload, dict):
            return self._default()
        state = self._default()
        state.update(payload)
        state["values"] = list(payload.get("values") or DEFAULT_IDENTITY["values"])
        state["goals"] = list(payload.get("goals") or DEFAULT_IDENTITY["goals"])
        state["boundaries"] = list(
            payload.get("boundaries") or DEFAULT_IDENTITY["boundaries"]
        )
        state["history"] = list(payload.get("history") or [])[-MAX_HISTORY:]
        state["competence"] = dict(payload.get("competence") or {})
        return state

    def _save(self) -> None:
        self.state["updated_at"] = time.time()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, self.path)

    # --------------------------------------------------------------- dialogue
    def observe_turn(
        self,
        user: str,
        reply: str,
        *,
        teacher: bool = False,
        unknown: bool = False,
    ) -> None:
        with self._lock:
            self.state["turns"] = int(self.state.get("turns") or 0) + 1
            self.state["last_user"] = str(user)[:400]
            self.state["last_reply"] = str(reply)[:400]
            self.state["last_teacher"] = bool(teacher)
            if unknown:
                self.state["competence"]["unknown_turns"] = (
                    int(self.state["competence"].get("unknown_turns") or 0) + 1
                )
            if teacher:
                self.state["competence"]["teacher_turns"] = (
                    int(self.state["competence"].get("teacher_turns") or 0) + 1
                )
            self._save()

    def context_text(self, max_chars: int = 420) -> str:
        """Compact self-context used to condition the character model."""
        goals = "; ".join(self.state.get("goals") or [])
        boundaries = "; ".join(self.state.get("boundaries") or [])
        last = str(self.state.get("last_reflection") or "")
        text = (
            f"Я — {self.state.get('name', 'Twelve')}. "
            f"{self.state.get('identity', '')} "
            f"Мои цели: {goals}. "
            f"Мои границы: {boundaries}. "
        )
        if last:
            text += f"Последнее наблюдение: {last} "
        return text[:max_chars]

    # ------------------------------------------------------------- reflection
    def reflect(self, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        evidence = evidence or {}
        brain = evidence.get("brain") or {}
        graph = evidence.get("graph") or {}
        actions = list(evidence.get("actions") or [])
        language = evidence.get("language") or {}
        workspace = list(evidence.get("workspace") or [])
        quarantine = list(evidence.get("quarantine") or [])

        heads = brain.get("heads") or []
        head_count = len(heads) if isinstance(heads, list) else int(heads or 0)
        efficiency = _num(brain.get("efficiency"))
        blind = _num(brain.get("blind_accuracy"))
        nodes = int(graph.get("nodes") or 0)
        edges = int(graph.get("edges") or 0)
        turns = int(self.state.get("turns") or language.get("turns") or 0)
        chars = int(language.get("chars") or 0)
        files = len(workspace)

        lines = [
            f"Я — {self.state.get('name', 'Twelve')}.",
        ]
        if head_count or efficiency is not None:
            lines.append(
                f"Мой мозг сейчас: {head_count} голов, "
                f"эффективность {_fmt(efficiency)}, слепая точность {_fmt(blind)}."
            )
        lines.append(f"Я вижу {nodes} узлов и {edges} связей в графе.")
        lines.append(
            f"Я помню {turns} разговоров и {chars} символов языка."
        )
        lines.append(f"В моей рабочей директории {files} файл(ов).")
        if quarantine:
            lines.append(f"В карантине {len(quarantine)} линий.")
        if actions:
            last = actions[0] if isinstance(actions[0], dict) else {}
            lines.append(
                "Последнее действие: "
                f"{last.get('action', '?')} {last.get('target', '')}."
            )
        lines.append(
            "Я не управляю песочницей: действия разрешает политика, "
            "а не мой текст."
        )
        narrative = " ".join(line for line in lines if line)

        with self._lock:
            self.state["reflections"] = int(self.state.get("reflections") or 0) + 1
            self.state["last_reflection"] = narrative
            history = list(self.state.get("history") or [])
            history.append(
                {
                    "ts": time.time(),
                    "text": narrative,
                    "facts": {
                        "heads": head_count,
                        "efficiency": efficiency,
                        "blind_accuracy": blind,
                        "nodes": nodes,
                        "edges": edges,
                        "turns": turns,
                        "chars": chars,
                        "workspace_files": files,
                        "quarantine": len(quarantine),
                    },
                }
            )
            self.state["history"] = history[-MAX_HISTORY:]
            self.state["competence"] = {
                **dict(self.state.get("competence") or {}),
                "heads": head_count,
                "efficiency": efficiency,
                "blind_accuracy": blind,
                "nodes": nodes,
                "edges": edges,
                "turns": turns,
                "language_chars": chars,
                "workspace_files": files,
            }
            self._save()
        return {
            "ok": True,
            "narrative": narrative,
            "self": self.status(),
        }

    # ----------------------------------------------------------------- output
    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": self.state.get("name"),
            "kind": self.state.get("kind"),
            "identity": self.state.get("identity"),
            "values": list(self.state.get("values") or []),
            "goals": list(self.state.get("goals") or []),
            "boundaries": list(self.state.get("boundaries") or []),
            "turns": int(self.state.get("turns") or 0),
            "reflections": int(self.state.get("reflections") or 0),
            "last_reflection": self.state.get("last_reflection") or "",
            "last_user": self.state.get("last_user") or "",
            "last_reply": self.state.get("last_reply") or "",
            "last_teacher": bool(self.state.get("last_teacher")),
            "competence": dict(self.state.get("competence") or {}),
            "history": list(self.state.get("history") or [])[-8:],
            "path": str(self.path),
        }


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _fmt(value: float | None) -> str:
    return "?" if value is None else f"{value:.3f}"

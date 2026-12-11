from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .actions import ActionExecutor
from .agent import AgentWorkflow
from .ai.engine import ExpertSystem
from .ai.neural import neural_status, train_applicability
from .bisect import bisect_brain, bisect_graph
from .brain.store import BrainStore
from .builder import GraphBuilder
from .config import Settings, settings as default_settings
from .language import ChatService
from .sandbox import Sandbox
from .self_model import SelfModel
from .store import StateStore


class TwelveApp:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self.sandbox = Sandbox(settings)
        self.store = StateStore(settings)
        self.builder = GraphBuilder(settings)
        self.actions = ActionExecutor(settings, self.sandbox)
        self.ai = ExpertSystem(settings, self.sandbox)
        self.agent = AgentWorkflow(
            settings,
            self.sandbox,
            self.actions,
            self.ai,
            self.store,
            self.builder,
        )
        self._scan_lock = threading.Lock()
        self.self_model = SelfModel(settings)
        self._chat: ChatService | None = None
        self._chat_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "graph": self.store.summary(),
            "sandbox": self.sandbox.status().to_dict(),
            "actions": self.actions.budget(),
            "ai": self.ai.summary(),
            "brain": self.ai.brain.status() if self.ai.brain is not None else {},
            "self": self.self_model.status(),
            "settings": {
                "project_root": str(self.settings.project_root),
                "allowed_roots": [str(root) for root in self.settings.allowed_roots],
                "fs_roots": [str(root) for root in self.settings.fs_roots],
                "max_graph_nodes": self.settings.max_graph_nodes,
                "max_graph_deltas": self.settings.max_graph_deltas,
                "fs_max_depth": self.settings.fs_max_depth,
                "fs_max_entries": self.settings.fs_max_entries,
                "action_budget": self.settings.action_budget,
            },
        }

    def scan(self, payload: dict[str, Any]) -> dict[str, Any]:
        include_proc = bool(payload.get("include_proc", True))
        include_fs = bool(payload.get("include_fs", True))
        include_sys = bool(payload.get("include_sys", False))
        max_depth = _clamp_int(payload.get("max_depth"), 0, 8, self.settings.fs_max_depth)
        max_entries = _clamp_int(
            payload.get("max_entries"), 1, 5000, self.settings.fs_max_entries
        )
        roots_payload = payload.get("roots")
        roots = None
        if roots_payload:
            if isinstance(roots_payload, str):
                roots_payload = [roots_payload]
            if not isinstance(roots_payload, list):
                raise ValueError("roots must be a list of paths")
            if not all(isinstance(item, str) and item.strip() for item in roots_payload):
                raise ValueError("roots must contain non-empty strings")
            roots = self.builder.validate_roots(roots_payload)
        if include_sys:
            sys_root = Path("/sys/class")
            if not sys_root.exists():
                include_sys = False
            else:
                self.builder.validate_roots([sys_root])
        with self._scan_lock:
            graph = self.builder.build(
                fs_roots=roots,
                include_proc=include_proc,
                include_fs=include_fs,
                include_sys=include_sys,
                max_depth=max_depth,
                max_entries=max_entries,
            )
            self.store.set_graph(graph)
            self.actions.reset_budget()
        return self.status()

    def graph(self, max_nodes: int | None = None) -> dict[str, Any]:
        payload = self.store.current()
        if max_nodes is None or max_nodes <= 0:
            return payload
        nodes = payload.get("nodes", [])
        if len(nodes) <= max_nodes:
            return payload
        keep = nodes[:max_nodes]
        keep_ids = {node["id"] for node in keep}
        return {
            **payload,
            "nodes": keep,
            "edges": [
                edge
                for edge in payload.get("edges", [])
                if edge["src"] in keep_ids and edge["dst"] in keep_ids
            ],
            "truncated": True,
            "max_nodes": max_nodes,
        }

    def node(self, node_id: str) -> dict[str, Any]:
        graph = self.store.current_graph()
        node = graph.get(node_id)
        if node is None:
            raise KeyError(node_id)
        return {
            "ok": True,
            "node": node.to_dict(),
            "neighbors": graph.neighbors(node_id),
        }

    def action(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action")
        target = payload.get("target")
        modifier = payload.get("modifier") or {}
        if not isinstance(action, str) or not action.strip():
            raise ValueError("action must be a non-empty string")
        if not isinstance(target, str) or not target:
            raise ValueError("target must be a non-empty string")
        if not isinstance(modifier, dict):
            raise ValueError("modifier must be an object")
        return self.actions.execute(action, target, modifier)

    def snapshot(self) -> dict[str, Any]:
        return {"ok": True, "graph": self.store.snapshot()}

    def snapshots(self) -> list[dict[str, Any]]:
        return self.store.list_snapshots()

    def load_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        return {"ok": True, "graph": self.store.load_snapshot(snapshot_id)}

    def deltas(self, limit: int = 20) -> dict[str, Any]:
        return {
            "ok": True,
            "deltas": self.store.list_deltas(limit),
            "last": self.store.summary().get("last_delta"),
        }

    def delta(self, delta_id: str) -> dict[str, Any]:
        return {"ok": True, "delta": self.store.load_delta(delta_id)}

    def versions(self, limit: int = 20) -> dict[str, Any]:
        return {
            "ok": True,
            "version": self.store.summary().get("version", 0),
            "versions": self.store.list_versions(limit),
        }

    def bisect(self, payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode") or "graph").strip().lower()
        if mode not in {"graph", "brain"}:
            raise ValueError("mode must be 'graph' or 'brain'")
        if mode == "brain":
            threshold = payload.get("threshold")
            if threshold is None:
                raise ValueError("brain bisection requires a threshold")
            result = bisect_brain(
                BrainStore(self.settings),
                metric=str(payload.get("metric") or "efficiency"),
                direction=str(payload.get("direction") or "below"),
                threshold=float(threshold),
                since=payload.get("since"),
            )
        else:
            target = payload.get("target")
            if not isinstance(target, dict):
                raise ValueError("graph bisection requires a target object")
            result = bisect_graph(
                self.store,
                target,
                from_version=_optional_int(payload.get("from_version")),
                to_version=_optional_int(payload.get("to_version")),
            )
        return {"ok": True, **result}

    # ------------------------------------------------------------------ AI layer
    def ai_status(self) -> dict[str, Any]:
        return {"ok": True, **self.ai.summary()}

    def ai_model(self) -> dict[str, Any]:
        return self.ai.model_payload()

    def ai_snapshot(self) -> dict[str, Any]:
        return {"ok": True, "snapshot": self.ai.snapshot()}

    # ------------------------------------------------------------------ brain
    def _brain(self):
        if self.ai.brain is None:
            raise ValueError("neural brain is unavailable: no sandbox attached")
        return self.ai.brain

    def brain_status(self) -> dict[str, Any]:
        return {"ok": True, **self._brain().status()}

    def brain_model(self) -> dict[str, Any]:
        return self._brain().model()

    def brain_backups(self) -> dict[str, Any]:
        brain = self._brain()
        return {
            "ok": True,
            "backups": brain.store.list_backups(),
            "events": brain.store.events(120),
            "status": brain.status(),
        }

    def brain_train(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = _clamp_int(payload.get("epochs"), 1, 200, 30)
        lr = _clamp_float(payload.get("lr"), 0.0005, 0.5, 0.08)
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        label = payload.get("label")
        if label is not None and not isinstance(label, str):
            raise ValueError("label must be a string")
        return self._brain().train(
            epochs=epochs, lr=lr, seed=seed, limit=limit, label=label or "Training run"
        )

    def brain_evolve(self, payload: dict[str, Any]) -> dict[str, Any]:
        generations = _clamp_int(payload.get("generations"), 1, 12, 3)
        population = _clamp_int(payload.get("population"), 1, 8, 4)
        epochs = _clamp_int(payload.get("epochs_per_candidate"), 1, 30, 6)
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        structural = bool(payload.get("structural", True))
        architecture = bool(payload.get("architecture", False))
        llm_model = payload.get("llm_model")
        if llm_model is not None and not isinstance(llm_model, str):
            raise ValueError("llm_model must be a string")
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        return self._brain().evolve(
            generations=generations,
            population=population,
            structural=structural,
            architecture=architecture,
            epochs_per_candidate=epochs,
            seed=seed,
            limit=limit,
            llm_model=llm_model or None,
        )

    def brain_backup(self, payload: dict[str, Any]) -> dict[str, Any]:
        label = payload.get("label") or "Manual backup"
        if not isinstance(label, str):
            raise ValueError("label must be a string")
        return self._brain().create_backup(label)

    def brain_restore(self, payload: dict[str, Any]) -> dict[str, Any]:
        backup_id = payload.get("backup_id") or payload.get("id")
        if not isinstance(backup_id, str) or not backup_id:
            raise ValueError("backup_id must be a non-empty string")
        return self._brain().restore(backup_id)

    def brain_audit(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        restore_to = payload.get("restore_to")
        if restore_to is not None and not isinstance(restore_to, str):
            raise ValueError("restore_to must be a string")
        return self._brain().audit(
            seed=seed,
            limit=limit,
            quarantine_on_fail=bool(payload.get("quarantine_on_fail", False)),
            restore_to=restore_to or None,
        )

    def brain_quarantine(self, payload: dict[str, Any]) -> dict[str, Any]:
        backup_id = payload.get("backup_id") or payload.get("id")
        if backup_id is not None and not isinstance(backup_id, str):
            raise ValueError("backup_id must be a string")
        reason = payload.get("reason") or "Manual quarantine"
        category = payload.get("category") or "manual"
        source = payload.get("source") or "manual"
        restore_to = payload.get("restore_to")
        for value, name in (
            (reason, "reason"),
            (category, "category"),
            (source, "source"),
        ):
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
        if restore_to is not None and not isinstance(restore_to, str):
            raise ValueError("restore_to must be a string")
        bisection = payload.get("bisection")
        if bisection is not None and not isinstance(bisection, dict):
            raise ValueError("bisection must be an object")
        return self._brain().quarantine(
            backup_id or None,
            reason=reason,
            category=category,
            source=source,
            restore_to=restore_to or None,
            bisection=bisection,
        )

    def brain_quarantine_list(self, limit: int = 40) -> dict[str, Any]:
        return self._brain().list_quarantine(limit)

    def brain_immune_status(self) -> dict[str, Any]:
        return self._brain().immune_status()

    def brain_immune(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        restore_to = payload.get("restore_to")
        if restore_to is not None and not isinstance(restore_to, str):
            raise ValueError("restore_to must be a string")
        return self._brain().immune(
            seed=seed,
            limit=limit,
            restore_to=restore_to or None,
            dry_run=bool(payload.get("dry_run", False)),
        )

    def brain_audit_module(self, payload: dict[str, Any]) -> dict[str, Any]:
        module_id = payload.get("module") or payload.get("module_id")
        if not isinstance(module_id, str) or not module_id:
            raise ValueError("module must be a non-empty string")
        llm_model = payload.get("llm_model")
        if llm_model is not None and not isinstance(llm_model, str):
            raise ValueError("llm_model must be a string")
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        return self._brain().audit_module(
            module_id,
            model=llm_model or None,
            seed=seed,
            limit=limit,
        )

    def brain_evolution_status(self) -> dict[str, Any]:
        return self._brain().evolution_status()

    def brain_evolve_modules(self, payload: dict[str, Any]) -> dict[str, Any]:
        candidates = payload.get("candidates")
        if candidates is not None and not (
            isinstance(candidates, list)
            and all(isinstance(item, str) and item for item in candidates)
        ):
            raise ValueError("candidates must be a list of module ids")
        llm_model = payload.get("llm_model")
        if llm_model is not None and not isinstance(llm_model, str):
            raise ValueError("llm_model must be a string")
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 4, 500, 160)
        return self._brain().evolve_modules(
            candidates=candidates,
            promote_all=bool(payload.get("all", False)),
            model=llm_model or None,
            seed=seed,
            limit=limit,
        )

    def brain_evolve_primitives(self, payload: dict[str, Any]) -> dict[str, Any]:
        candidates = payload.get("candidates")
        if candidates is not None and not (
            isinstance(candidates, list)
            and all(isinstance(item, str) and item for item in candidates)
        ):
            raise ValueError("candidates must be a list of primitive actions")
        return self._brain().evolve_primitives(
            candidates=candidates,
            promote_all=bool(payload.get("all", False)),
        )

    def ai_analyze(self, payload: dict[str, Any]) -> dict[str, Any]:
        focus = payload.get("focus_node_id")
        if focus is not None and not isinstance(focus, str):
            raise ValueError("focus_node_id must be a string or null")
        goal = payload.get("goal", "recon")
        if not isinstance(goal, str):
            raise ValueError("goal must be a string")
        max_hypotheses = _clamp_int(payload.get("max_hypotheses"), 1, 48, 12)
        graph = self.store.current_graph()
        if not graph.nodes:
            raise ValueError("graph is empty; run a scan before AI analysis")
        snapshot = self.ai.analyze(
            graph,
            focus_node_id=focus or None,
            goal=goal,
            max_hypotheses=max_hypotheses,
        )
        return snapshot

    def agent_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        goal = payload.get("goal", "recon")
        if not isinstance(goal, str):
            raise ValueError("goal must be a string")
        max_steps = _clamp_int(payload.get("max_steps"), 1, 12, 5)
        focus = payload.get("focus_node_id")
        if focus is not None and not isinstance(focus, str):
            raise ValueError("focus_node_id must be a string or null")
        return self.agent.run(
            goal=goal,
            max_steps=max_steps,
            focus_node_id=focus or None,
            rescan=bool(payload.get("rescan", False)),
        )

    # ----------------------------------------------------------- self / chat
    def _chat_service(self) -> ChatService:
        if self._chat is None:
            with self._chat_lock:
                if self._chat is None:
                    self._chat = ChatService(
                        self.settings,
                        self_model=self.self_model,
                        lazy=True,
                    )
        return self._chat

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        learn = payload.get("learn", True)
        if not isinstance(learn, bool):
            raise ValueError("learn must be a boolean")
        teach = payload.get("teach")
        if teach is not None and not isinstance(teach, bool):
            raise ValueError("teach must be a boolean or null")
        seed = payload.get("seed")
        seed = None if seed is None else _clamp_int(seed, 0, 10_000_000, 0)
        result = self._chat_service().chat(
            message, learn=learn, teach=teach, seed=seed
        )
        result["self"] = self.self_model.status()
        every = int(self.settings.self_reflect_every)
        turns = int(result["self"].get("turns") or 0)
        if every > 0 and turns and turns % every == 0:
            reflection = self.self_model.reflect(self._self_evidence())
            result["reflection"] = reflection["narrative"]
            result["self"] = reflection["self"]
        return result

    def chat_history(self, limit: int = 40) -> dict[str, Any]:
        service = self._chat_service()
        return service.history(limit)

    def chat_accept(self) -> dict[str, Any]:
        result = self._chat_service().accept_last()
        result["self"] = self.self_model.status()
        return result

    def language_status(self) -> dict[str, Any]:
        service = self._chat
        if service is None:
            from .language import CharLanguageModel, DialogueStore

            path = Path(self.settings.language_dir) / "model.json"
            language = None
            if path.exists():
                try:
                    language = CharLanguageModel.load(path).status()
                except (OSError, ValueError, KeyError, TypeError):
                    language = None
            return {
                "ok": True,
                "language": language,
                "turns": DialogueStore(self.settings).turn_count(),
                "teacher": bool(self.settings.enable_dialogue_teacher),
                "self": self.self_model.status(),
            }
        return {
            "ok": True,
            "language": service.model.status(),
            "turns": service.store.turn_count(),
            "teacher": bool(self.settings.enable_dialogue_teacher),
            "self": self.self_model.status(),
        }

    def self_status(self) -> dict[str, Any]:
        return self.self_model.status()

    def self_reflect(self) -> dict[str, Any]:
        return self.self_model.reflect(self._self_evidence())

    def _self_evidence(self) -> dict[str, Any]:
        brain = self.ai.brain.status() if self.ai.brain is not None else {}
        topology = brain.get("topology") or {}
        heads = topology.get("heads") or (brain.get("architecture") or {}).get("heads") or []
        summary = self.store.summary()
        stats = summary.get("stats") or {}
        language = self._chat.model.status() if self._chat is not None else {}
        workspace = self.sandbox.workspace_files(32)
        quarantine = (
            self.ai.brain.store.list_quarantine(40)
            if self.ai.brain is not None
            else []
        )
        return {
            "brain": {**brain, "heads": heads},
            "graph": stats,
            "actions": self.actions.recent(12),
            "language": language,
            "workspace": workspace,
            "quarantine": quarantine,
        }

    def workspace_status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "workspace_root": str(self.sandbox.workspace_root),
            "files": self.sandbox.workspace_files(64),
        }

    def workspace_write(self, payload: dict[str, Any]) -> dict[str, Any]:
        path = payload.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string")
        content = payload.get("content", "")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        append = payload.get("append", False)
        if not isinstance(append, bool):
            raise ValueError("append must be a boolean")
        result = self.sandbox.workspace_write(path, content, append=append)
        return {
            "ok": True,
            "result": result,
            "workspace_root": str(self.sandbox.workspace_root),
            "files": self.sandbox.workspace_files(64),
        }

    def neural_status(self) -> dict[str, Any]:
        return neural_status(self.settings)

    def neural_train(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = _clamp_int(payload.get("seed"), 1, 10_000_000, self.settings.brain_seed)
        limit = payload.get("limit")
        limit = None if limit in (None, 0) else _clamp_int(limit, 16, 1000, 240)
        epochs = _clamp_int(payload.get("epochs"), 1, 500, 40)
        result = train_applicability(
            self.settings,
            self.sandbox,
            seed=seed,
            limit=limit,
            epochs=epochs,
        )
        result["reloaded"] = self.ai.reload_neural()
        return result


class TwelveHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: TwelveApp) -> None:
        self.app = app
        super().__init__(address, TwelveRequestHandler)


class TwelveRequestHandler(BaseHTTPRequestHandler):
    server_version = "Twelve/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> TwelveApp:
        return self.server.app  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            if path == "/" or path == "/index.html":
                self._serve_file(self.app.settings.web_dir / "index.html")
                return
            if path.startswith("/static/"):
                relative = path[len("/static/") :]
                self._serve_static(relative)
                return
            if path == "/api/status":
                self._send_json(self.app.status())
                return
            if path == "/api/graph":
                max_nodes = _query_int(query, "max_nodes", None)
                self._send_json(self.app.graph(max_nodes=max_nodes))
                return
            if path.startswith("/api/node/"):
                node_id = path[len("/api/node/") :]
                self._send_json(self.app.node(node_id))
                return
            if path == "/api/snapshots":
                self._send_json({"ok": True, "snapshots": self.app.snapshots()})
                return
            if path.startswith("/api/snapshots/"):
                snapshot_id = path[len("/api/snapshots/") :]
                self._send_json(self.app.load_snapshot(snapshot_id))
                return
            if path == "/api/deltas":
                limit = _query_int(query, "limit", 20) or 20
                self._send_json(self.app.deltas(limit))
                return
            if path == "/api/versions":
                limit = _query_int(query, "limit", 20) or 20
                self._send_json(self.app.versions(limit))
                return
            if path.startswith("/api/deltas/"):
                delta_id = path[len("/api/deltas/") :]
                self._send_json(self.app.delta(delta_id))
                return
            if path == "/api/log":
                limit = _query_int(query, "limit", 50) or 50
                self._send_json({"ok": True, "entries": self.app.actions.recent(limit)})
                return
            if path == "/api/ai/status":
                self._send_json(self.app.ai_status())
                return
            if path == "/api/ai/model":
                self._send_json(self.app.ai_model())
                return
            if path == "/api/ai/snapshot":
                self._send_json(self.app.ai_snapshot())
                return
            if path == "/api/brain/status":
                self._send_json(self.app.brain_status())
                return
            if path == "/api/brain/model":
                self._send_json(self.app.brain_model())
                return
            if path == "/api/brain/backups":
                self._send_json(self.app.brain_backups())
                return
            if path == "/api/brain/quarantine":
                limit = _query_int(query, "limit", 40) or 40
                self._send_json(self.app.brain_quarantine_list(limit))
                return
            if path == "/api/brain/immune":
                self._send_json(self.app.brain_immune_status())
                return
            if path == "/api/brain/evolution":
                self._send_json(self.app.brain_evolution_status())
                return
            if path == "/api/chat/history":
                limit = _query_int(query, "limit", 40) or 40
                self._send_json(self.app.chat_history(limit))
                return
            if path == "/api/language":
                self._send_json(self.app.language_status())
                return
            if path == "/api/self":
                self._send_json(self.app.self_status())
                return
            if path == "/api/workspace":
                self._send_json(self.app.workspace_status())
                return
            if path == "/api/ai/neural":
                self._send_json(self.app.neural_status())
                return
            self._send_json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            self._send_json({"ok": False, "error": f"not found: {exc}"}, HTTPStatus.NOT_FOUND)
        except PermissionError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.FORBIDDEN)
        except KeyError as exc:
            self._send_json({"ok": False, "error": f"not found: {exc}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:  # pragma: no cover - last-resort API guard
            self._send_json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            payload = self._read_json_body()
            if path == "/api/scan":
                self._send_json(self.app.scan(payload))
                return
            if path == "/api/snapshot":
                self._send_json(self.app.snapshot())
                return
            if path == "/api/action":
                self._send_json(self.app.action(payload))
                return
            if path == "/api/ai/analyze":
                self._send_json(self.app.ai_analyze(payload))
                return
            if path == "/api/agent/run":
                self._send_json(self.app.agent_run(payload))
                return
            if path == "/api/brain/train":
                self._send_json(self.app.brain_train(payload))
                return
            if path == "/api/brain/evolve":
                self._send_json(self.app.brain_evolve(payload))
                return
            if path == "/api/brain/backup":
                self._send_json(self.app.brain_backup(payload))
                return
            if path == "/api/brain/restore":
                self._send_json(self.app.brain_restore(payload))
                return
            if path == "/api/brain/audit":
                self._send_json(self.app.brain_audit(payload))
                return
            if path == "/api/brain/audit-module":
                self._send_json(self.app.brain_audit_module(payload))
                return
            if path == "/api/brain/quarantine":
                self._send_json(self.app.brain_quarantine(payload))
                return
            if path == "/api/brain/immune":
                self._send_json(self.app.brain_immune(payload))
                return
            if path == "/api/brain/evolve-modules":
                self._send_json(self.app.brain_evolve_modules(payload))
                return
            if path == "/api/brain/evolve-primitives":
                self._send_json(self.app.brain_evolve_primitives(payload))
                return
            if path == "/api/chat":
                self._send_json(self.app.chat(payload))
                return
            if path == "/api/chat/accept":
                self._send_json(self.app.chat_accept())
                return
            if path == "/api/self/reflect":
                self._send_json(self.app.self_reflect())
                return
            if path == "/api/workspace":
                self._send_json(self.app.workspace_write(payload))
                return
            if path == "/api/ai/neural/train":
                self._send_json(self.app.neural_train(payload))
                return
            if path == "/api/bisect":
                self._send_json(self.app.bisect(payload))
                return
            self._send_json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except PermissionError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.FORBIDDEN)
        except FileNotFoundError as exc:
            self._send_json({"ok": False, "error": f"not found: {exc}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:  # pragma: no cover - last-resort API guard
            self._send_json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length > 1_048_576:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        if not raw.strip():
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _serve_static(self, relative: str) -> None:
        if not relative or relative.endswith("/"):
            raise FileNotFoundError(relative)
        web_root = self.app.settings.web_dir.resolve()
        candidate = (web_root / relative).resolve()
        try:
            candidate.relative_to(web_root)
        except ValueError as exc:
            raise PermissionError("static path escapes web root") from exc
        self._serve_file(candidate)

    def _serve_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(str(path))
        content = path.read_bytes()
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep the console readable; the JSONL action log is the audit trail.
        if args and str(args[0]).startswith("GET /api/"):
            return
        super().log_message(fmt, *args)


def make_server(settings: Settings | None = None) -> tuple[TwelveHTTPServer, TwelveApp]:
    settings = settings or default_settings
    app = TwelveApp(settings)
    server = TwelveHTTPServer((settings.host, settings.port), app)
    return server, app


def serve(settings: Settings | None = None) -> None:
    settings = settings or default_settings
    server, _ = make_server(settings)
    host, port = server.server_address[:2]
    print(f"Twelve UI: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


def _clamp_int(value: Any, minimum: int, maximum: int, default: int) -> int:
    if value is None:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _clamp_float(value: Any, minimum: float, maximum: float, default: float) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("version bounds must be integers") from exc


def _query_int(query: dict[str, list[str]], name: str, default: int | None) -> int | None:
    values = query.get(name)
    if not values:
        return default
    try:
        return int(values[0])
    except ValueError:
        return default

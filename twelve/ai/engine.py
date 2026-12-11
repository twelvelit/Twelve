from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

from ..architecture import active_modules
from ..brain.service import BrainService
from ..config import Settings
from ..model import Graph, Node
from .base import ALLOWED_ACTIONS, AnalysisContext, Expert, Hypothesis, Oracle, json_safe
from .consilium import Consilium
from .experts import default_experts, explain_route
from .oracles import default_oracles
from .store import AIStore


MODEL_VERSION = "static-0.3"
VALID_GOALS = {"recon", "privilege", "network", "defense"}
VERDICT_RANK = {"recommend": 0, "inspect": 1, "low_value": 2, "reject": 3}


class ExpertSystem:
    """Static expert system + oracle consilium skeleton.

    The system is deliberately deterministic and dependency-free. It routes
    graph nodes to rule-based experts, turns their findings into action
    hypotheses, and asks the oracle consilium to score those hypotheses before
    anything runs. There is no learning loop in Phase 1.
    """

    def __init__(self, settings: Settings, sandbox: Any | None = None) -> None:
        self.settings = settings
        self.sandbox = sandbox
        self.experts: list[Expert] = default_experts()
        self.oracles: list[Oracle] = default_oracles()
        from .neural import load_neural_expert, load_neural_oracle

        self.neural_oracle = load_neural_oracle(settings)
        self.neural_expert = load_neural_expert(settings)
        if self.neural_oracle is not None:
            self.oracles.append(self.neural_oracle)
        if self.neural_expert is not None:
            self.experts.append(self.neural_expert)
        self.consilium = Consilium(self.oracles)
        self.store = AIStore(settings)
        self.brain = BrainService(settings, sandbox) if sandbox is not None else None
        self._lock = threading.RLock()
        self._registry_signature: tuple[str, ...] | None = None
        self._refresh_registry(force=True)
        if self.store.get() is None:
            self.store.save(self._registry_snapshot())

    # ------------------------------------------------------------------ registry
    def _current_module_ids(self) -> set[str]:
        if self.brain is None:
            return set()
        try:
            payload = self.brain.store.current()
        except Exception:
            return set()
        topology = payload.get("topology") or {}
        weights = payload.get("weights") or {}
        heads = topology.get("heads") or weights.get("heads") or []
        return {spec.id for spec in active_modules(heads)}

    def _refresh_registry(self, *, force: bool = False) -> None:
        """Synchronise static modules with the current neural architecture.

        A restored Golden Base snapshot therefore drops architectural modules
        immediately; an accepted architecture evolution activates them without
        restarting the process.
        """
        module_ids = self._current_module_ids()
        signature = tuple(sorted(module_ids))
        if not force and signature == self._registry_signature:
            return
        self._registry_signature = signature
        experts = default_experts(module_ids)
        if getattr(self, "neural_expert", None) is not None:
            experts.append(self.neural_expert)
        self.experts = experts
        oracles = default_oracles(module_ids)
        if getattr(self, "neural_oracle", None) is not None:
            oracles.append(self.neural_oracle)
        self.oracles = oracles
        self.consilium = Consilium(self.oracles)

    def reload_neural(self) -> bool:
        """Reload the neural applicability oracle/expert after offline training."""
        from .neural import load_neural_expert, load_neural_oracle

        self.neural_oracle = load_neural_oracle(self.settings)
        self.neural_expert = load_neural_expert(self.settings)
        self._refresh_registry(force=True)
        return self.neural_oracle is not None

    def experts_metadata(self) -> list[dict[str, Any]]:
        self._refresh_registry()
        snapshot = self.store.get() or {}
        metrics = snapshot.get("expert_metrics") or {}
        routing = snapshot.get("routing") or {}
        active = set(routing.get("active") or [])
        result: list[dict[str, Any]] = []
        for expert in self.experts:
            row = expert.metadata()
            row["metrics"] = metrics.get(expert.id) or _empty_expert_metrics()
            if not active:
                row["status"] = "ready"
            elif expert.id in active:
                row["status"] = "active"
            else:
                row["status"] = "sleeping"
            result.append(row)
        return result

    def oracles_metadata(self) -> list[dict[str, Any]]:
        self._refresh_registry()
        snapshot = self.store.get() or {}
        summary = (snapshot.get("consilium") or {})
        metrics = summary.get("oracles") or {}
        result: list[dict[str, Any]] = []
        for oracle in self.oracles:
            row = oracle.metadata()
            row["metrics"] = metrics.get(oracle.id) or {
                "count": 0,
                "mean_confidence": 0.0,
                "mean_score": 0.0,
            }
            row["status"] = "static"
            result.append(row)
        return result

    def module_graph(self, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        self._refresh_registry()
        if snapshot is None:
            snapshot = self.store.get() or {}
        expert_metrics = snapshot.get("expert_metrics") or {}
        routing = snapshot.get("routing") or {}
        active = set(routing.get("active") or [])
        oracle_metrics = (snapshot.get("consilium") or {}).get("oracles") or {}

        nodes: list[dict[str, Any]] = [
            {
                "id": "module_router",
                "kind": "router",
                "label": "Thalamus",
                "domain": "routing",
                "status": "active" if active else "ready",
                "priority": 100,
                "meta": {
                    "role": "router",
                    "description": "Selects active experts by focus node kind and goal.",
                },
                "metrics": {
                    "active_experts": len(active),
                    "candidates": len(self.experts),
                },
            },
            {
                "id": "module_consilium",
                "kind": "consilium",
                "label": "Oracle Consilium",
                "domain": "consilium",
                "status": "static",
                "priority": 100,
                "meta": {
                    "role": "consilium",
                    "description": "Combines oracle predictions, disagreement and uncertainty.",
                    "version": MODEL_VERSION,
                },
                "metrics": {
                    "oracles": len(self.oracles),
                    "hypotheses": (snapshot.get("consilium") or {}).get("hypotheses", 0),
                    "agreement": (snapshot.get("consilium") or {}).get("agreement", 0.0),
                },
            },
        ]
        edges: list[dict[str, Any]] = [
            {
                "src": "module_router",
                "dst": "module_consilium",
                "kind": "activates",
                "features": {},
            }
        ]

        for expert in self.experts:
            node_id = _expert_node_id(expert.id)
            status = "active" if expert.id in active else ("sleeping" if active else "ready")
            nodes.append(
                {
                    "id": node_id,
                    "kind": "expert",
                    "label": expert.name,
                    "domain": expert.domain,
                    "status": status,
                    "priority": expert.priority,
                    "meta": {
                        "role": "expert",
                        "brain_head": f"expert_{expert.id}",
                        **expert.metadata(),
                    },
                    "metrics": expert_metrics.get(expert.id) or _empty_expert_metrics(),
                }
            )
            edges.append(
                {
                    "src": "module_router",
                    "dst": node_id,
                    "kind": "routes_to",
                    "features": {"status": status},
                }
            )
            edges.append(
                {
                    "src": node_id,
                    "dst": "module_consilium",
                    "kind": "proposes",
                    "features": {},
                }
            )

        for oracle in self.oracles:
            node_id = _oracle_node_id(oracle.id)
            nodes.append(
                {
                    "id": node_id,
                    "kind": "oracle",
                    "label": oracle.name,
                    "domain": oracle.target,
                    "status": "static",
                    "priority": round(oracle.weight * 100),
                    "meta": {
                        "role": "oracle",
                        "brain_head": oracle.id,
                        **oracle.metadata(),
                    },
                    "metrics": oracle_metrics.get(oracle.id)
                    or {"count": 0, "mean_confidence": 0.0, "mean_score": 0.0},
                }
            )
            edges.append(
                {
                    "src": "module_consilium",
                    "dst": node_id,
                    "kind": "queries",
                    "features": {"weight": oracle.weight},
                }
            )
            edges.append(
                {
                    "src": node_id,
                    "dst": "module_consilium",
                    "kind": "predicts",
                    "features": {"weight": oracle.weight},
                }
            )

        return {
            "version": MODEL_VERSION,
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "experts": len(self.experts),
                "oracles": len(self.oracles),
                "modules": len(nodes),
                "edges": len(edges),
            },
        }

    def model_payload(self) -> dict[str, Any]:
        self._refresh_registry()
        snapshot = self.store.get() or {}
        return {
            "ok": True,
            "model_version": MODEL_VERSION,
            "snapshot_id": snapshot.get("snapshot_id"),
            "created_at": snapshot.get("created_at"),
            "graph_snapshot_id": snapshot.get("graph_snapshot_id"),
            "goal": snapshot.get("goal"),
            "focus": snapshot.get("focus"),
            "module_graph": self.module_graph(),
            "experts": self.experts_metadata(),
            "oracles": self.oracles_metadata(),
            "consilium": snapshot.get("consilium") or {},
            "brain": snapshot.get("brain") or {},
            "routing": snapshot.get("routing") or {},
            "stats": snapshot.get("stats") or {},
            "hypotheses": snapshot.get("hypotheses") or [],
            "errors": snapshot.get("errors") or [],
        }

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> dict[str, Any]:
        self._refresh_registry()
        return self.store.get() or self._registry_snapshot()

    def summary(self) -> dict[str, Any]:
        self._refresh_registry()
        snapshot = self.snapshot()
        consilium = snapshot.get("consilium") or {}
        return {
            "model_version": snapshot.get("model_version", MODEL_VERSION),
            "snapshot_id": snapshot.get("snapshot_id"),
            "created_at": snapshot.get("created_at"),
            "graph_snapshot_id": snapshot.get("graph_snapshot_id"),
            "goal": snapshot.get("goal"),
            "focus": snapshot.get("focus"),
            "status": snapshot.get("status", "ready"),
            "stats": snapshot.get("stats") or {},
            "consilium": consilium,
            "experts": len(self.experts),
            "oracles": len(self.oracles),
            "active_experts": (snapshot.get("routing") or {}).get("active") or [],
            "routing_hint": consilium.get("routing_hint") or {},
            "brain": snapshot.get("brain") or (
                self.brain.status() if self.brain is not None else {}
            ),
        }

    def analyze(
        self,
        graph: Graph,
        *,
        focus_node_id: str | None = None,
        goal: str = "recon",
        max_hypotheses: int = 12,
    ) -> dict[str, Any]:
        self._refresh_registry()
        goal = (goal or "recon").strip().lower()
        if goal not in VALID_GOALS:
            goal = "recon"
        limit = max(1, min(48, int(max_hypotheses)))
        focus: Node | None = None
        if focus_node_id:
            focus = graph.get(focus_node_id)
            if focus is None:
                raise ValueError(f"focus node not found: {focus_node_id}")

        context = AnalysisContext(
            graph,
            focus_node_id=focus_node_id,
            goal=goal,
            max_hypotheses=limit,
            sandbox=self.sandbox,
        )
        routing_table = explain_route(self.experts, context)
        active_experts = [row["expert_id"] for row in routing_table if row["active"]]
        active_set = set(active_experts)

        errors: list[dict[str, Any]] = []
        collected: dict[str, Hypothesis] = {}
        for expert in self.experts:
            if expert.id not in active_set:
                continue
            try:
                hypotheses = expert.analyze(context)
            except Exception as exc:  # one expert must not kill the pass
                errors.append(
                    {
                        "expert_id": expert.id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            for hypothesis in hypotheses:
                if hypothesis.action.action not in ALLOWED_ACTIONS:
                    continue
                if not hypothesis.action.target:
                    continue
                hypothesis.id = _hypothesis_id(hypothesis)
                existing = collected.get(hypothesis.id)
                if existing is None:
                    collected[hypothesis.id] = hypothesis
                else:
                    existing.priority = max(existing.priority, hypothesis.priority)
                    for tag in hypothesis.tags:
                        if tag not in existing.tags:
                            existing.tags.append(tag)

        hypotheses = list(collected.values())
        hypotheses.sort(key=lambda item: item.priority, reverse=True)
        hypotheses = hypotheses[: max(limit * 2, limit)]
        hypotheses, consilium_summary = self.consilium.evaluate(hypotheses, context)
        if self.brain is not None:
            for hypothesis in hypotheses:
                try:
                    hypothesis.neural = self.brain.predict_hypothesis(hypothesis, context)
                except Exception as exc:  # neural support is advisory only
                    hypothesis.neural = {
                        "enabled": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        hypotheses.sort(
            key=lambda item: (
                VERDICT_RANK.get(item.verdict, 9),
                -item.score,
                -item.priority,
                item.title,
            )
        )
        hypotheses = hypotheses[:limit]
        consilium_summary = _finalize_summary(consilium_summary, hypotheses)
        consilium_summary["routing_hint"] = self.consilium.routing_hint(consilium_summary)

        expert_metrics = self._expert_metrics(hypotheses, active_experts, errors)
        snapshot = {
            "ok": True,
            "status": "analyzed",
            "model_version": MODEL_VERSION,
            "snapshot_id": _new_snapshot_id(),
            "created_at": time.time(),
            "graph_snapshot_id": graph.metadata.get("snapshot_id"),
            "goal": goal,
            "focus": _focus_payload(focus),
            "routing": {
                "active": active_experts,
                "table": routing_table,
                "prefetch": [
                    row["expert_id"]
                    for row in routing_table
                    if row["active"]
                ][:3],
            },
            "experts": [expert.metadata() for expert in self.experts],
            "oracles": [oracle.metadata() for oracle in self.oracles],
            "expert_metrics": expert_metrics,
            "hypotheses": [hypothesis.to_dict() for hypothesis in hypotheses],
            "consilium": consilium_summary,
            "brain": self.brain.status() if self.brain is not None else {},
            "errors": errors,
            "stats": {
                "experts": len(self.experts),
                "oracles": len(self.oracles),
                "active_experts": len(active_experts),
                "hypotheses": len(hypotheses),
                "recommended": consilium_summary["verdicts"].get("recommend", 0),
                "inspect": consilium_summary["verdicts"].get("inspect", 0),
                "rejected": consilium_summary["verdicts"].get("reject", 0),
                "low_value": consilium_summary["verdicts"].get("low_value", 0),
                "mean_score": consilium_summary["mean_score"],
                "uncertainty": consilium_summary["uncertainty"],
                "agreement": consilium_summary["agreement"],
                "errors": len(errors),
            },
        }
        snapshot["module_graph"] = self.module_graph(snapshot)
        with self._lock:
            self.store.save(snapshot)
        return snapshot

    # ------------------------------------------------------------------ helpers
    def _registry_snapshot(self) -> dict[str, Any]:
        routing_table = [
            {
                "expert_id": expert.id,
                "active": False,
                "score": expert.priority / 100,
                "reason": "registry snapshot: no graph analysis yet",
                "priority": expert.priority,
            }
            for expert in self.experts
        ]
        routing_table.sort(key=lambda row: row["priority"], reverse=True)
        return {
            "ok": True,
            "status": "ready",
            "model_version": MODEL_VERSION,
            "snapshot_id": _new_snapshot_id(),
            "created_at": time.time(),
            "graph_snapshot_id": None,
            "goal": "idle",
            "focus": None,
            "routing": {
                "active": [],
                "table": routing_table,
                "prefetch": [row["expert_id"] for row in routing_table[:3]],
            },
            "experts": [expert.metadata() for expert in self.experts],
            "oracles": [oracle.metadata() for oracle in self.oracles],
            "expert_metrics": {
                expert.id: _empty_expert_metrics() for expert in self.experts
            },
            "hypotheses": [],
            "consilium": {
                "hypotheses": 0,
                "verdicts": {"recommend": 0, "inspect": 0, "low_value": 0, "reject": 0},
                "mean_score": 0.0,
                "mean_confidence": 0.0,
                "disagreement": 0.0,
                "uncertainty": 0.0,
                "agreement": 1.0,
                "oracles": {
                    oracle.id: {"count": 0, "mean_confidence": 0.0, "mean_score": 0.0}
                    for oracle in self.oracles
                },
                "top_hypothesis": None,
                "uncertain": [],
                "routing_hint": {"agreement": 1.0, "uncertainty": 0.0, "action": "continue"},
            },
            "errors": [],
            "stats": {
                "experts": len(self.experts),
                "oracles": len(self.oracles),
                "active_experts": 0,
                "hypotheses": 0,
                "recommended": 0,
                "inspect": 0,
                "rejected": 0,
                "low_value": 0,
                "mean_score": 0.0,
                "uncertainty": 0.0,
                "agreement": 1.0,
                "errors": 0,
            },
        }

    def _expert_metrics(
        self,
        hypotheses: list[Hypothesis],
        active_experts: list[str],
        errors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for expert in self.experts:
            rows = [item for item in hypotheses if item.expert_id == expert.id]
            metrics[expert.id] = {
                "active": expert.id in active_experts,
                "hypotheses": len(rows),
                "recommended": sum(1 for item in rows if item.verdict == "recommend"),
                "mean_score": round(
                    sum(item.score for item in rows) / len(rows), 4
                )
                if rows
                else 0.0,
                "errors": sum(1 for item in errors if item["expert_id"] == expert.id),
            }
        return metrics


def _new_snapshot_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    millis = int((time.time() % 1) * 1000)
    return f"ai_{stamp}_{millis:03d}"


def _hypothesis_id(hypothesis: Hypothesis) -> str:
    payload = json.dumps(
        {
            "expert": hypothesis.expert_id,
            "action": hypothesis.action.action,
            "target": hypothesis.action.target,
            "modifier": json_safe(hypothesis.action.modifier),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()
    return f"hyp_{digest[:14]}"


def _expert_node_id(expert_id: str) -> str:
    return f"expert_{expert_id}"


def _oracle_node_id(oracle_id: str) -> str:
    return f"oracle_{oracle_id}"


def _focus_payload(node: Node | None) -> dict[str, Any] | None:
    if node is None:
        return None
    return {
        "id": node.id,
        "kind": node.kind,
        "label": node.label,
        "features": json_safe(
            {
                key: node.features.get(key)
                for key in ("pid", "comm", "uid", "path", "state", "protocol", "target")
                if key in node.features
            }
        ),
    }


def _empty_expert_metrics() -> dict[str, Any]:
    return {
        "active": False,
        "hypotheses": 0,
        "recommended": 0,
        "mean_score": 0.0,
        "errors": 0,
    }


def _finalize_summary(
    summary: dict[str, Any],
    hypotheses: list[Hypothesis],
) -> dict[str, Any]:
    """Recompute top-level numbers after truncation to the requested limit."""
    verdicts = {"recommend": 0, "inspect": 0, "low_value": 0, "reject": 0}
    for hypothesis in hypotheses:
        verdicts[hypothesis.verdict] = verdicts.get(hypothesis.verdict, 0) + 1
    count = len(hypotheses)
    if count:
        mean_score = sum(item.score for item in hypotheses) / count
        mean_confidence = sum(item.consilium.get("confidence", 0.0) for item in hypotheses) / count
        mean_disagreement = sum(item.consilium.get("disagreement", 0.0) for item in hypotheses) / count
        mean_uncertainty = sum(item.consilium.get("uncertainty", 0.0) for item in hypotheses) / count
    else:
        mean_score = mean_confidence = mean_disagreement = mean_uncertainty = 0.0
    top = max(hypotheses, key=lambda item: item.score, default=None)
    summary.update(
        {
            "hypotheses": count,
            "verdicts": verdicts,
            "mean_score": round(mean_score, 4),
            "mean_confidence": round(mean_confidence, 4),
            "disagreement": round(mean_disagreement, 4),
            "uncertainty": round(mean_uncertainty, 4),
            "agreement": round(1.0 - mean_disagreement, 4),
            "top_hypothesis": {
                "id": top.id,
                "title": top.title,
                "score": top.score,
                "verdict": top.verdict,
            }
            if top
            else None,
        }
    )
    return summary

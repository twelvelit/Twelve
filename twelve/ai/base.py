from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..model import Graph, Node


ALLOWED_ACTIONS = {"read", "stat", "list", "exec", "write", "hash", "search"}
VERDICT_ORDER = {"recommend": 0, "inspect": 1, "low_value": 2, "reject": 3}


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class ActionSpec:
    action: str
    target: str
    target_node_id: str | None = None
    modifier: dict[str, Any] = field(default_factory=dict)
    action_id: str = ""
    modifier_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "target_node_id": self.target_node_id,
            "modifier": json_safe(self.modifier),
            "action_id": self.action_id or self.action,
            "modifier_id": self.modifier_id,
        }


@dataclass
class Hypothesis:
    id: str
    expert_id: str
    title: str
    summary: str
    action: ActionSpec
    target_kind: str
    tags: list[str] = field(default_factory=list)
    priority: int = 50
    oracles: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    verdict: str = "inspect"
    consilium: dict[str, Any] = field(default_factory=dict)
    neural: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "expert_id": self.expert_id,
            "title": self.title,
            "summary": self.summary,
            "action": self.action.to_dict(),
            "target_kind": self.target_kind,
            "tags": list(self.tags),
            "priority": self.priority,
            "oracles": json_safe(self.oracles),
            "score": round(float(self.score), 4),
            "verdict": self.verdict,
            "consilium": json_safe(self.consilium),
            "neural": json_safe(self.neural),
        }


@dataclass
class OraclePrediction:
    oracle_id: str
    target: str
    value: Any
    confidence: float
    rationale: str
    details: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "oracle_id": self.oracle_id,
            "target": self.target,
            "value": json_safe(self.value),
            "confidence": round(max(0.0, min(1.0, float(self.confidence))), 4),
            "rationale": self.rationale,
            "details": json_safe(self.details),
            "score": round(max(0.0, min(1.0, float(self.score))), 4),
        }


class AnalysisContext:
    def __init__(
        self,
        graph: Graph,
        *,
        focus_node_id: str | None = None,
        goal: str = "recon",
        max_hypotheses: int = 12,
        sandbox: Any | None = None,
    ) -> None:
        self.graph = graph
        self.focus_node_id = focus_node_id
        self.goal = goal
        self.max_hypotheses = max(1, min(64, int(max_hypotheses)))
        self.sandbox = sandbox

    @property
    def focus(self) -> Node | None:
        if not self.focus_node_id:
            return None
        return self.graph.get(self.focus_node_id)

    def node(self, node_id: str) -> Node | None:
        return self.graph.get(node_id)

    def nodes(self, kind: str | None = None) -> list[Node]:
        if kind is None:
            return list(self.graph.nodes.values())
        return [node for node in self.graph.nodes.values() if node.kind == kind]

    def degree(self, node_id: str) -> int:
        return sum(1 for edge in self.graph.edges.values() if edge.src == node_id or edge.dst == node_id)

    def owners_of_socket(self, socket_id: str) -> list[Node]:
        result: list[Node] = []
        for edge in self.graph.edges.values():
            if edge.kind == "has_fd" and edge.dst == socket_id:
                process = self.graph.get(edge.src)
                if process and process.kind == "process":
                    result.append(process)
        return result

    def process_path(self, node: Node, suffix: str = "status") -> str | None:
        pid = node.features.get("pid")
        if node.kind != "process" or pid is None:
            return None
        return f"/proc/{int(pid)}/{suffix}"

    def actionable_path(self, node: Node | None) -> str | None:
        if node is None:
            return None
        if node.kind == "process":
            return self.process_path(node, "status")
        if node.kind in {"file", "dir"}:
            return node.features.get("path")
        if node.kind == "mount":
            return node.features.get("target")
        return None

    def interesting_nodes(self, kind: str, score_fn: Any, limit: int = 4) -> list[Node]:
        scored = [(score_fn(node), node) for node in self.nodes(kind)]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [node for score, node in scored[:limit] if score > 0]


class Expert:
    id = "expert"
    name = "Expert"
    domain = "generic"
    description = ""
    version = "0.1.0"
    priority = 50
    handles: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def can_handle(self, context: AnalysisContext) -> bool:
        if not self.handles:
            return True
        focus = context.focus
        if focus is None:
            return True
        return focus.kind in self.handles

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
            "version": self.version,
            "priority": self.priority,
            "handles": list(self.handles),
            "tags": list(self.tags),
        }

    def make_hypothesis(
        self,
        context: AnalysisContext,
        *,
        title: str,
        summary: str,
        action: str,
        target: str,
        target_node: Node | None,
        tags: Iterable[str] = (),
        priority: int | None = None,
        modifier: dict[str, Any] | None = None,
    ) -> Hypothesis:
        return Hypothesis(
            id="",
            expert_id=self.id,
            title=title,
            summary=summary,
            action=ActionSpec(
                action=action,
                target=target,
                target_node_id=target_node.id if target_node else None,
                modifier=modifier or {},
            ),
            target_kind=target_node.kind if target_node else "unknown",
            tags=list(tags),
            priority=self.priority if priority is None else priority,
        )


class Oracle:
    id = "oracle"
    name = "Oracle"
    target = "generic"
    description = ""
    version = "0.1.0"
    weight = 0.2

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "target": self.target,
            "description": self.description,
            "version": self.version,
            "weight": self.weight,
        }

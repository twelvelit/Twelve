from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable


def stable_id(kind: str, key: str) -> str:
    """Deterministic, opaque node/edge identifier.

    The ID is derived from the semantic key, never from the display label.
    This keeps references stable when a human-readable label changes.
    """
    digest = hashlib.sha1(f"{kind}:{key}".encode("utf-8", "replace")).hexdigest()
    return f"{kind[:3]}_{digest[:16]}"


def _now() -> float:
    return time.time()


@dataclass
class Node:
    id: str
    kind: str
    label: str
    features: dict[str, Any] = field(default_factory=dict)
    first_seen: float = field(default_factory=_now)
    last_seen: float = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "features": self.features,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Node":
        return cls(
            id=payload["id"],
            kind=payload["kind"],
            label=payload.get("label", payload["id"]),
            features=dict(payload.get("features") or {}),
            first_seen=float(payload.get("first_seen", _now())),
            last_seen=float(payload.get("last_seen", _now())),
        )


@dataclass
class Edge:
    src: str
    dst: str
    kind: str
    features: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return stable_id("edge", f"{self.src}|{self.kind}|{self.dst}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "features": self.features,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Edge":
        return cls(
            src=payload["src"],
            dst=payload["dst"],
            kind=payload["kind"],
            features=dict(payload.get("features") or {}),
        )


class Graph:
    """In-memory property graph with stable IDs and typed edges."""

    def __init__(self, metadata: dict[str, Any] | None = None) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self.metadata: dict[str, Any] = dict(metadata or {})

    def add_node(
        self,
        kind: str,
        key: str,
        label: str,
        features: dict[str, Any] | None = None,
        *,
        node_id: str | None = None,
    ) -> Node:
        nid = node_id or stable_id(kind, key)
        existing = self.nodes.get(nid)
        if existing is None:
            node = Node(id=nid, kind=kind, label=label, features=dict(features or {}))
            self.nodes[nid] = node
            return node
        existing.last_seen = _now()
        if label and label != existing.label:
            existing.label = label
        if features:
            existing.features.update(features)
        return existing

    def add_edge(
        self,
        src: str,
        dst: str,
        kind: str,
        features: dict[str, Any] | None = None,
    ) -> Edge | None:
        if src not in self.nodes or dst not in self.nodes:
            return None
        edge = Edge(src=src, dst=dst, kind=kind, features=dict(features or {}))
        existing = self.edges.get(edge.id)
        if existing is None:
            self.edges[edge.id] = edge
            return edge
        if features:
            existing.features.update(features)
        return existing

    def get(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def neighbors(self, node_id: str) -> list[dict[str, Any]]:
        if node_id not in self.nodes:
            return []
        result: list[dict[str, Any]] = []
        for edge in self.edges.values():
            if edge.src == node_id:
                other = self.nodes.get(edge.dst)
                direction = "out"
            elif edge.dst == node_id:
                other = self.nodes.get(edge.src)
                direction = "in"
            else:
                continue
            if other is None:
                continue
            result.append(
                {
                    "direction": direction,
                    "edge": edge.to_dict(),
                    "node": {
                        "id": other.id,
                        "kind": other.kind,
                        "label": other.label,
                    },
                }
            )
        result.sort(key=lambda item: (item["node"]["kind"], item["node"]["label"]))
        return result

    def merge(self, other: "Graph") -> "Graph":
        for node in other.nodes.values():
            self.add_node(
                node.kind,
                node.id,
                node.label,
                node.features,
                node_id=node.id,
            )
        for edge in other.edges.values():
            self.add_edge(edge.src, edge.dst, edge.kind, edge.features)
        self.metadata.update(other.metadata)
        return self

    def prune(self, max_nodes: int) -> "Graph":
        if len(self.nodes) <= max_nodes:
            return self
        priority = {
            "host": 0,
            "process": 1,
            "socket": 2,
            "mount": 3,
            "user": 4,
            "dir": 5,
            "file": 6,
        }

        def sort_key(node: Node) -> tuple[int, int, str]:
            depth = int(node.features.get("depth", 0) or 0)
            return (priority.get(node.kind, 9), depth, node.label)

        keep_ids = {
            node.id
            for node in sorted(self.nodes.values(), key=sort_key)[:max_nodes]
        }
        self.nodes = {nid: node for nid, node in self.nodes.items() if nid in keep_ids}
        self.edges = {
            eid: edge
            for eid, edge in self.edges.items()
            if edge.src in keep_ids and edge.dst in keep_ids
        }
        self.metadata["pruned"] = True
        self.metadata["max_nodes"] = max_nodes
        return self

    def stats(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for node in self.nodes.values():
            kinds[node.kind] = kinds.get(node.kind, 0) + 1
        edge_kinds: dict[str, int] = {}
        for edge in self.edges.values():
            edge_kinds[edge.kind] = edge_kinds.get(edge.kind, 0) + 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "node_kinds": kinds,
            "edge_kinds": edge_kinds,
        }

    def to_dict(self, max_nodes: int | None = None) -> dict[str, Any]:
        nodes = list(self.nodes.values())
        if max_nodes is not None and len(nodes) > max_nodes:
            nodes = sorted(
                nodes,
                key=lambda n: (n.kind not in {"process", "socket", "mount", "host"}, n.label),
            )[:max_nodes]
        node_ids = {node.id for node in nodes}
        edges = [
            edge.to_dict()
            for edge in self.edges.values()
            if edge.src in node_ids and edge.dst in node_ids
        ]
        return {
            "metadata": self.metadata,
            "stats": self.stats(),
            "nodes": [node.to_dict() for node in nodes],
            "edges": edges,
        }

    def to_json(self, max_nodes: int | None = None) -> str:
        return json.dumps(self.to_dict(max_nodes=max_nodes), ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Graph":
        graph = cls(metadata=payload.get("metadata") or {})
        for node_payload in payload.get("nodes", []):
            node = Node.from_dict(node_payload)
            graph.nodes[node.id] = node
        for edge_payload in payload.get("edges", []):
            edge = Edge.from_dict(edge_payload)
            graph.edges[edge.id] = edge
        return graph

    def iter_nodes(self, kinds: Iterable[str] | None = None) -> Iterable[Node]:
        allowed = set(kinds) if kinds else None
        for node in self.nodes.values():
            if allowed is None or node.kind in allowed:
                yield node

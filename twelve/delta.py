from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from typing import Any, Iterable

from .model import Edge, Graph, Node


MAX_ITEMS = 160
MAX_HIGHLIGHTS = 16
MAX_FIELD_VALUE = 160

# Fields that are either pure session bookkeeping or high-frequency resource
# noise. They stay visible in the graph but do not define a semantic delta.
IGNORED_FIELDS = frozenset(
    {
        "first_seen",
        "last_seen",
        "rss_pages",
        "vm_rss_kb",
        "vsize",
        "threads",
    }
)

SECURITY_FIELDS = frozenset(
    {
        "mode",
        "uid",
        "gid",
        "suid",
        "sgid",
        "sticky",
        "cap_eff",
        "seccomp",
        "no_new_privs",
        "cmdline",
        "exe",
        "symlink_target",
    }
)
OWNER_FIELDS = frozenset({"uid", "gid"})
CAPABILITY_FIELDS = frozenset(
    {"suid", "sgid", "sticky", "cap_eff", "seccomp", "no_new_privs"}
)
CONTENT_FIELDS = frozenset({"size", "mtime", "nlink", "inode", "device", "suffix"})
LIFECYCLE_FIELDS = frozenset(
    {
        "state",
        "pid",
        "ppid",
        "comm",
        "starttime",
        "fd_count",
        "remote",
        "local",
        "protocol",
        "family",
        "type",
        "flags",
        "options",
        "target",
        "fstype",
        "source",
        "depth",
        "path",
        "name",
        "is_dir",
        "is_symlink",
    }
)

KIND_FEATURES = {
    "file": "delta:kind_file",
    "dir": "delta:kind_dir",
    "process": "delta:kind_process",
    "socket": "delta:kind_socket",
    "mount": "delta:kind_mount",
    "user": "delta:kind_user",
}


def compare_graphs(
    previous: Graph | None,
    current: Graph,
    *,
    from_snapshot: str | None = None,
    to_snapshot: str | None = None,
    initial: bool = False,
    max_items: int = MAX_ITEMS,
) -> dict[str, Any]:
    """Compute a semantic transition between two graph snapshots.

    The delta is based on stable node/edge IDs, so a changed label does not
    masquerade as a new node. High-frequency resource counters are ignored;
    permission, ownership, capability, content and lifecycle changes are kept.
    """
    started = time.perf_counter()
    max_items = max(1, min(1000, int(max_items)))
    prev_nodes = dict(previous.nodes) if previous is not None else {}
    curr_nodes = current.nodes
    prev_edges = dict(previous.edges) if previous is not None else {}
    curr_edges = current.edges

    added_ids = sorted(set(curr_nodes) - set(prev_nodes))
    removed_ids = sorted(set(prev_nodes) - set(curr_nodes))
    common_ids = sorted(set(prev_nodes) & set(curr_nodes))

    changed_nodes: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    for node_id in common_ids:
        changes = _diff_features(
            prev_nodes[node_id].features, curr_nodes[node_id].features
        )
        if not changes:
            continue
        for row in changes:
            class_counts[row["class"]] += 1
        changed_nodes.append(_changed_node(curr_nodes[node_id], changes))

    added_edges = [curr_edges[eid] for eid in sorted(set(curr_edges) - set(prev_edges))]
    removed_edges = [prev_edges[eid] for eid in sorted(set(prev_edges) - set(curr_edges))]
    common_edges = sorted(set(prev_edges) & set(curr_edges))
    changed_edges: list[dict[str, Any]] = []
    for edge_id in common_edges:
        changes = _diff_features(prev_edges[edge_id].features, curr_edges[edge_id].features)
        if not changes:
            continue
        for row in changes:
            class_counts[row["class"]] += 1
        changed_edges.append(
            {
                **_edge_ref(curr_edges[edge_id]),
                "changes": changes,
            }
        )

    added_kind = Counter(curr_nodes[nid].kind for nid in added_ids)
    removed_kind = Counter(prev_nodes[nid].kind for nid in removed_ids)
    changed_kind = Counter(row["kind"] for row in changed_nodes)
    counts = {
        "nodes_before": len(prev_nodes),
        "nodes_after": len(curr_nodes),
        "edges_before": len(prev_edges),
        "edges_after": len(curr_edges),
        "added_nodes": len(added_ids),
        "removed_nodes": len(removed_ids),
        "changed_nodes": len(changed_nodes),
        "added_edges": len(added_edges),
        "removed_edges": len(removed_edges),
        "changed_edges": len(changed_edges),
    }
    score, significant = _significance(
        added_kind=added_kind,
        removed_kind=removed_kind,
        changed_kind=changed_kind,
        class_counts=class_counts,
        counts=counts,
        initial=initial,
    )
    delta_id = _new_delta_id(from_snapshot, to_snapshot, counts, class_counts)
    highlights = _highlights(
        added_nodes=[curr_nodes[nid] for nid in added_ids],
        removed_nodes=[prev_nodes[nid] for nid in removed_ids],
        changed_nodes=changed_nodes,
        limit=MAX_HIGHLIGHTS,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return {
        "id": delta_id,
        "from_snapshot": from_snapshot,
        "to_snapshot": to_snapshot,
        "created_at": time.time(),
        "elapsed_ms": elapsed_ms,
        "initial": bool(initial),
        "significant": bool(significant),
        "score": round(max(0.0, min(1.0, score)), 6),
        "summary": _summary(counts, class_counts),
        "counts": counts,
        "by_kind": {
            "added": dict(sorted(added_kind.items())),
            "removed": dict(sorted(removed_kind.items())),
            "changed": dict(sorted(changed_kind.items())),
        },
        "change_classes": dict(sorted(class_counts.items())),
        "added_nodes": [
            _node_ref(curr_nodes[nid]) for nid in added_ids[:max_items]
        ],
        "removed_nodes": [
            _node_ref(prev_nodes[nid]) for nid in removed_ids[:max_items]
        ],
        "changed_nodes": changed_nodes[:max_items],
        "added_edges": [_edge_ref(edge) for edge in added_edges[:max_items]],
        "removed_edges": [_edge_ref(edge) for edge in removed_edges[:max_items]],
        "changed_edges": changed_edges[:max_items],
        "truncated": any(
            len(items) > max_items
            for items in (
                added_ids,
                removed_ids,
                changed_nodes,
                added_edges,
                removed_edges,
                changed_edges,
            )
        ),
        "highlights": highlights,
    }


def delta_summary(delta: dict[str, Any], *, max_ids: int = 16) -> dict[str, Any]:
    """Compact, metadata-safe view of a delta for status and UI."""
    max_ids = max(1, min(128, int(max_ids)))

    def ids(rows: Iterable[dict[str, Any]]) -> list[str]:
        return [str(row.get("id")) for row in list(rows)[:max_ids]]

    return {
        "id": delta.get("id"),
        "version": int(delta.get("version", 0) or 0),
        "from_snapshot": delta.get("from_snapshot"),
        "to_snapshot": delta.get("to_snapshot"),
        "created_at": delta.get("created_at"),
        "initial": bool(delta.get("initial")),
        "significant": bool(delta.get("significant")),
        "score": delta.get("score", 0.0),
        "summary": delta.get("summary") or "",
        "counts": delta.get("counts") or {},
        "by_kind": delta.get("by_kind") or {},
        "change_classes": delta.get("change_classes") or {},
        "added_ids": ids(delta.get("added_nodes") or []),
        "removed_ids": ids(delta.get("removed_nodes") or []),
        "changed_ids": ids(delta.get("changed_nodes") or []),
        "highlights": list(delta.get("highlights") or []),
    }


def delta_feature_values(delta: dict[str, Any]) -> dict[str, float]:
    """Map a delta into the appended graph-delta feature group."""
    counts = delta.get("counts") or {}
    by_kind = delta.get("by_kind") or {}
    classes = delta.get("change_classes") or {}
    node_delta = sum(
        int(counts.get(key, 0) or 0)
        for key in ("added_nodes", "removed_nodes", "changed_nodes")
    )
    edge_delta = sum(
        int(counts.get(key, 0) or 0)
        for key in ("added_edges", "removed_edges", "changed_edges")
    )
    kinds = Counter()
    for bucket in ("added", "removed", "changed"):
        for kind, count in (by_kind.get(bucket) or {}).items():
            kinds[str(kind)] += int(count)
    total = max(1, node_delta + edge_delta)
    values = {
        "action:observe": 1.0,
        "delta:initial": float(bool(delta.get("initial"))),
        "delta:added_log": _clip(math.log1p(max(0, int(counts.get("added_nodes", 0)))) / 8.0),
        "delta:removed_log": _clip(
            math.log1p(max(0, int(counts.get("removed_nodes", 0)))) / 8.0
        ),
        "delta:changed_log": _clip(
            math.log1p(max(0, int(counts.get("changed_nodes", 0)))) / 8.0
        ),
        "delta:edge_added_log": _clip(
            math.log1p(max(0, int(counts.get("added_edges", 0)))) / 8.0
        ),
        "delta:edge_removed_log": _clip(
            math.log1p(max(0, int(counts.get("removed_edges", 0)))) / 8.0
        ),
        "delta:edge_changed_log": _clip(
            math.log1p(max(0, int(counts.get("changed_edges", 0)))) / 8.0
        ),
        "delta:churn_log": _clip(math.log1p(total) / 8.0),
        "delta:mode_change": float(int(classes.get("security", 0)) > 0),
        "delta:owner_change": float(int(classes.get("owner", 0)) > 0),
        "delta:capability_change": float(int(classes.get("capability", 0)) > 0),
        "delta:content_change": float(int(classes.get("content", 0)) > 0),
        "delta:lifecycle_change": float(int(classes.get("lifecycle", 0)) > 0),
        "delta:security_change": float(
            any(int(classes.get(key, 0)) > 0 for key in ("security", "owner", "capability"))
        ),
        "delta:score": _clip(float(delta.get("score", 0.0) or 0.0)),
    }
    for kind, name in KIND_FEATURES.items():
        values[name] = float(kinds.get(kind, 0) > 0)
    return values


def delta_history_feature_values(
    history: Iterable[dict[str, Any]],
    delta: dict[str, Any],
    *,
    window: int = 8,
) -> dict[str, float]:
    """Encode the recent delta chain as features for the current transition.

    ``history`` is chronological (oldest first) and must not include ``delta``.
    The values describe trend, idle streaks, recurrence of the same nodes/kinds
    and whether the previous steps were significant. This is how the brain
    learns from change history rather than isolated snapshots.
    """
    window = max(1, min(32, int(window)))
    recent = list(history)[-window:]
    if not recent:
        return {
            "delta:hist_chain": 0.0,
            "delta:hist_prev_score": 0.0,
            "delta:hist_prev_significant": 0.0,
            "delta:hist_significant_rate": 0.0,
            "delta:hist_mean_score": 0.0,
            "delta:hist_max_score": 0.0,
            "delta:hist_churn_mean": 0.0,
            "delta:hist_churn_trend": 0.0,
            "delta:hist_idle_streak": 0.0,
            "delta:hist_prev_added": 0.0,
            "delta:hist_prev_removed": 0.0,
            "delta:hist_prev_changed": 0.0,
            "delta:hist_recurrence": 0.0,
            "delta:hist_kind_overlap": 0.0,
        }

    scores = [float(row.get("score", 0.0) or 0.0) for row in recent]
    churns = [float(_churn(row.get("counts") or {})) for row in recent]
    significant = [bool(row.get("significant")) for row in recent]
    churn_mean = sum(churns) / len(churns)
    current_churn = float(_churn(delta.get("counts") or {}))
    trend = (current_churn - churn_mean) / max(1.0, churn_mean + current_churn)
    idle_streak = 0
    for row in reversed(recent):
        if row.get("significant"):
            break
        idle_streak += 1
    previous = recent[-1]
    previous_counts = previous.get("counts") or {}
    current_counts = delta.get("counts") or {}

    current_ids = _delta_ids(delta)
    older_ids: set[str] = set()
    for row in recent[-4:]:
        older_ids |= _delta_ids(row)
    recurrence = (
        len(current_ids & older_ids) / len(current_ids) if current_ids else 0.0
    )

    current_kinds = _delta_kinds(delta)
    previous_kinds: set[str] = set()
    for row in recent[-4:]:
        previous_kinds |= _delta_kinds(row)
    union = current_kinds | previous_kinds
    kind_overlap = len(current_kinds & previous_kinds) / len(union) if union else 0.0

    return {
        "delta:hist_chain": _clip(len(history) / 32.0),
        "delta:hist_prev_score": _clip(scores[-1]),
        "delta:hist_prev_significant": float(significant[-1]),
        "delta:hist_significant_rate": _clip(
            sum(1 for value in significant if value) / len(significant)
        ),
        "delta:hist_mean_score": _clip(sum(scores) / len(scores)),
        "delta:hist_max_score": _clip(max(scores)),
        "delta:hist_churn_mean": _clip(math.log1p(churn_mean) / 8.0),
        "delta:hist_churn_trend": _clip((trend + 1.0) / 2.0),
        "delta:hist_idle_streak": _clip(idle_streak / 8.0),
        "delta:hist_prev_added": _clip(
            math.log1p(max(0, int(previous_counts.get("added_nodes", 0)))) / 8.0
        ),
        "delta:hist_prev_removed": _clip(
            math.log1p(max(0, int(previous_counts.get("removed_nodes", 0)))) / 8.0
        ),
        "delta:hist_prev_changed": _clip(
            math.log1p(max(0, int(previous_counts.get("changed_nodes", 0)))) / 8.0
        ),
        "delta:hist_recurrence": _clip(recurrence),
        "delta:hist_kind_overlap": _clip(kind_overlap),
    }


def _churn(counts: dict[str, Any]) -> int:
    return sum(
        int(counts.get(key, 0) or 0)
        for key in (
            "added_nodes",
            "removed_nodes",
            "changed_nodes",
            "added_edges",
            "removed_edges",
            "changed_edges",
        )
    )


def _delta_ids(delta: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in ("added_nodes", "removed_nodes", "changed_nodes"):
        for row in delta.get(key) or []:
            value = row.get("id")
            if value:
                ids.add(str(value))
    if not ids:
        for key in ("added_ids", "removed_ids", "changed_ids"):
            for value in delta.get(key) or []:
                if value:
                    ids.add(str(value))
    return ids


def _delta_kinds(delta: dict[str, Any]) -> set[str]:
    kinds: set[str] = set()
    by_kind = delta.get("by_kind") or {}
    for bucket in ("added", "removed", "changed"):
        kinds.update(str(kind) for kind in (by_kind.get(bucket) or {}))
    if not kinds:
        for key in ("added_nodes", "removed_nodes", "changed_nodes"):
            for row in delta.get(key) or []:
                if row.get("kind"):
                    kinds.add(str(row["kind"]))
    return kinds


def _diff_features(
    before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, Any]]:
    keys = sorted((set(before) | set(after)) - IGNORED_FIELDS)
    changes: list[dict[str, Any]] = []
    for key in keys:
        old = before.get(key)
        new = after.get(key)
        if _freeze(old) == _freeze(new):
            continue
        changes.append(
            {
                "field": key,
                "class": _classify(key),
                "before": _field_value(old),
                "after": _field_value(new),
            }
        )
    return changes


def _classify(field: str) -> str:
    if field in CAPABILITY_FIELDS:
        return "capability"
    if field in OWNER_FIELDS:
        return "owner"
    if field in SECURITY_FIELDS:
        return "security"
    if field in CONTENT_FIELDS:
        return "content"
    if field in LIFECYCLE_FIELDS:
        return "lifecycle"
    return "other"


def _significance(
    *,
    added_kind: Counter[str],
    removed_kind: Counter[str],
    changed_kind: Counter[str],
    class_counts: Counter[str],
    counts: dict[str, int],
    initial: bool,
) -> tuple[float, bool]:
    if initial:
        return 0.0, False
    security = sum(
        int(class_counts.get(name, 0))
        for name in ("security", "owner", "capability")
    )
    content = int(class_counts.get("content", 0))
    lifecycle = int(class_counts.get("lifecycle", 0))
    sensitive_kinds = {"file", "dir", "mount", "user", "host", "socket"}
    sensitive_added = sum(
        count for kind, count in added_kind.items() if kind in sensitive_kinds
    )
    sensitive_removed = sum(
        count for kind, count in removed_kind.items() if kind in sensitive_kinds
    )
    process_churn = (
        int(added_kind.get("process", 0))
        + int(removed_kind.get("process", 0))
        + int(changed_kind.get("process", 0))
    )
    edge_churn = (
        int(counts.get("added_edges", 0))
        + int(counts.get("removed_edges", 0))
        + int(counts.get("changed_edges", 0))
    )
    score = 0.0
    if security:
        score += 0.35
    if sensitive_added or sensitive_removed:
        score += 0.25
    if content:
        score += 0.2
    if lifecycle:
        score += 0.1
    if process_churn > 3:
        score += 0.1
    if edge_churn > 8:
        score += 0.1
    significant = bool(
        security
        or sensitive_added
        or sensitive_removed
        or content
        or lifecycle > 3
        or process_churn > 4
        or edge_churn > 12
    )
    return min(1.0, score), significant


def _summary(counts: dict[str, int], classes: Counter[str]) -> str:
    parts: list[str] = []
    if counts["added_nodes"]:
        parts.append(f"+{counts['added_nodes']} nodes")
    if counts["removed_nodes"]:
        parts.append(f"-{counts['removed_nodes']} nodes")
    if counts["changed_nodes"]:
        parts.append(f"~{counts['changed_nodes']} changed")
    if counts["added_edges"]:
        parts.append(f"+{counts['added_edges']} edges")
    if counts["removed_edges"]:
        parts.append(f"-{counts['removed_edges']} edges")
    if counts["changed_edges"]:
        parts.append(f"~{counts['changed_edges']} edge fields")
    security = sum(
        int(classes.get(name, 0))
        for name in ("security", "owner", "capability")
    )
    if security:
        parts.append(f"security={security}")
    if classes.get("content"):
        parts.append(f"content={int(classes['content'])}")
    return " · ".join(parts) if parts else "no graph change"


def _highlights(
    *,
    added_nodes: list[Node],
    removed_nodes: list[Node],
    changed_nodes: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node in added_nodes:
        rows.append(_highlight(node, "added", ()))
    for node in removed_nodes:
        rows.append(_highlight(node, "removed", ()))
    for row in changed_nodes:
        rows.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "label": row["label"],
                "path": row.get("path"),
                "change": "changed",
                "fields": [change["field"] for change in row["changes"]],
            }
        )
    rows.sort(
        key=lambda row: (
            0 if row["change"] == "changed" else 1,
            row["kind"] not in {"file", "dir", "process", "mount"},
            row["label"],
        )
    )
    return rows[: max(1, int(limit))]


def _highlight(
    node: Node, change: str, fields: Iterable[str]
) -> dict[str, Any]:
    return {
        "id": node.id,
        "kind": node.kind,
        "label": node.label,
        "path": _short(node.features.get("path") or node.features.get("target")),
        "change": change,
        "fields": list(fields)[:12],
    }


def _node_ref(node: Node) -> dict[str, Any]:
    features = node.features or {}
    keys = (
        "path",
        "name",
        "mode",
        "size",
        "uid",
        "gid",
        "suid",
        "sgid",
        "sticky",
        "pid",
        "ppid",
        "comm",
        "state",
        "cap_eff",
        "seccomp",
        "no_new_privs",
        "cmdline",
        "exe",
        "cwd",
        "local",
        "remote",
        "protocol",
        "target",
        "fstype",
        "depth",
    )
    return {
        "id": node.id,
        "kind": node.kind,
        "label": node.label,
        "path": _short(features.get("path") or features.get("target")),
        "features": {key: _field_value(features[key]) for key in keys if key in features},
    }


def _changed_node(node: Node, changes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": node.id,
        "kind": node.kind,
        "label": node.label,
        "path": _short(node.features.get("path") or node.features.get("target")),
        "changes": changes,
    }


def _edge_ref(edge: Edge) -> dict[str, Any]:
    return {
        "id": edge.id,
        "src": edge.src,
        "dst": edge.dst,
        "kind": edge.kind,
        "features": {
            key: _field_value(value)
            for key, value in (edge.features or {}).items()
            if key in {"fd", "target"}
        },
    }


def _field_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _field_value(item)
            for key, item in list(value.items())[:24]
        }
    if isinstance(value, (list, tuple, set)):
        return [_field_value(item) for item in list(value)[:24]]
    if isinstance(value, str):
        return value[:MAX_FIELD_VALUE]
    if isinstance(value, float):
        return round(value, 6)
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple, set)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float):
        return round(value, 6)
    return value


def _short(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= 240 else text[:237] + "..."


def _clip(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 6)


def _new_delta_id(
    from_snapshot: str | None,
    to_snapshot: str | None,
    counts: dict[str, int],
    classes: Counter[str],
) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    millis = int((time.time() % 1) * 1000)
    seed = json.dumps(
        {
            "from": from_snapshot,
            "to": to_snapshot,
            "counts": counts,
            "classes": dict(sorted(classes.items())),
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:6]
    return f"delta_{stamp}_{millis:03d}_{digest}"

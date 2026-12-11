from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from .brain.store import BrainStore
from .store import StateStore


GRAPH_TARGETS = {"node", "absent_node", "edge", "field", "delta_score", "significant"}
GRAPH_OPS = {"exists", "eq", "neq", "contains", "gt", "gte", "lt", "lte"}
BRAIN_METRICS = {
    "efficiency",
    "accuracy",
    "blind_accuracy",
    "loss",
    "blind_loss",
    "calibration_error",
    "params",
    "hidden",
    "sparsity",
}


def bisect_sequence(
    items: list[Any],
    predicate: Callable[[Any], bool],
    *,
    verify_limit: int = 32,
) -> dict[str, Any]:
    """Find the first item where ``predicate`` becomes true.

    The chain is expected to be monotonic (false…false, true…true). For short
    chains the result is verified by looking at every item; longer chains keep
    the logarithmic path and report ``monotonic=None`` because checking every
    item would defeat the point of bisection.
    """
    if not items:
        raise ValueError("empty bisection range")
    total = len(items)
    checks: dict[int, bool] = {}

    def test(index: int) -> bool:
        if index not in checks:
            checks[index] = bool(predicate(items[index]))
        return checks[index]

    first = test(0)
    if first:
        return _sequence_result(
            total, 0, None, checks, True, "predicate is already true at the start"
        )
    last = test(total - 1)
    if not last:
        return _sequence_result(
            total, None, total - 1, checks, True, "predicate is false at the end"
        )

    low, high = 0, total - 1
    while low + 1 < high:
        mid = (low + high) // 2
        if test(mid):
            high = mid
        else:
            low = mid

    monotonic: bool | None = True
    method = "bisection"
    first_index, last_false_index = high, low
    if total <= max(2, int(verify_limit)):
        values = [test(index) for index in range(total)]
        monotonic = _is_monotonic(values)
        if not monotonic:
            first_index = next(
                (index for index, value in enumerate(values) if value), None
            )
            last_false_index = (
                first_index - 1
                if first_index is not None and first_index > 0
                else None
            )
            method = "linear (non-monotonic)"
    else:
        monotonic = None
    return _sequence_result(
        total,
        first_index,
        last_false_index,
        checks,
        monotonic,
        f"first true item at index {first_index}",
        method=method,
    )


def bisect_graph(
    store: StateStore,
    target: dict[str, Any],
    *,
    from_version: int | None = None,
    to_version: int | None = None,
) -> dict[str, Any]:
    """Bisect the retained graph version chain for a semantic target."""
    spec = validate_graph_target(target)
    items = _graph_items(store)
    if from_version is not None:
        items = [item for item in items if item["version"] >= int(from_version)]
    if to_version is not None:
        items = [item for item in items if item["version"] <= int(to_version)]
    if not items:
        raise ValueError("no versioned snapshots in the requested range")
    predicate = _graph_predicate(spec)
    result = bisect_sequence(
        items,
        lambda item: predicate(item),
    )
    return {
        "ok": True,
        "mode": "graph",
        "target": spec,
        "range": _range_summary(items),
        "first_true": _graph_row(items[result["first_index"]])
        if result["first_index"] is not None
        else None,
        "last_false": _graph_row(items[result["last_false_index"]])
        if result["last_false_index"] is not None
        else None,
        "checks": [
            {
                "version": items[row["index"]]["version"],
                "snapshot_id": items[row["index"]]["snapshot_id"],
                "match": row["value"],
            }
            for row in result["checks"]
        ],
        "monotonic": result["monotonic"],
        "method": result["method"],
        "total": result["total"],
        "message": result["message"],
    }


def bisect_brain(
    store: BrainStore,
    *,
    metric: str,
    direction: str,
    threshold: float,
    since: str | None = None,
) -> dict[str, Any]:
    """Bisect the brain backup lineage for the first backup that is 'bad'."""
    metric = str(metric or "").strip()
    if metric not in BRAIN_METRICS:
        raise ValueError(f"unknown brain metric: {metric}")
    direction = str(direction or "").strip().lower()
    if direction not in {"below", "above"}:
        raise ValueError("direction must be 'below' or 'above'")
    threshold = float(threshold)
    items = _brain_items(store)
    if since:
        index = next(
            (position for position, item in enumerate(items) if item["id"] == since),
            None,
        )
        if index is None:
            raise ValueError(f"unknown backup id: {since}")
        items = items[index:]
    if not items:
        raise ValueError("no brain backups in the requested range")

    def predicate(item: dict[str, Any]) -> bool:
        value = _brain_metric(item, metric)
        if value is None:
            return False
        return value < threshold if direction == "below" else value > threshold

    result = bisect_sequence(items, predicate)
    return {
        "ok": True,
        "mode": "brain",
        "metric": metric,
        "direction": direction,
        "threshold": threshold,
        "since": since,
        "range": {
            "from": items[0]["id"],
            "to": items[-1]["id"],
            "count": len(items),
        },
        "first_true": _brain_row(items[result["first_index"]], metric)
        if result["first_index"] is not None
        else None,
        "last_false": _brain_row(items[result["last_false_index"]], metric)
        if result["last_false_index"] is not None
        else None,
        "checks": [
            {
                "id": items[row["index"]]["id"],
                "label": items[row["index"]]["label"],
                "value": _brain_metric(items[row["index"]], metric),
                "bad": row["value"],
            }
            for row in result["checks"]
        ],
        "monotonic": result["monotonic"],
        "method": result["method"],
        "total": result["total"],
        "message": result["message"],
    }


def validate_graph_target(target: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(target, dict):
        raise ValueError("graph target must be an object")
    kind = str(target.get("kind") or "").strip()
    if kind not in GRAPH_TARGETS:
        raise ValueError(f"unknown graph target kind: {kind}")
    spec: dict[str, Any] = {"kind": kind}
    if kind in {"node", "absent_node", "edge"}:
        value = str(target.get("id") or "").strip()
        if not value:
            raise ValueError(f"{kind} target requires an id")
        spec["id"] = value
    elif kind == "field":
        field = str(target.get("field") or "").strip()
        if not field:
            raise ValueError("field target requires a field name")
        op = str(target.get("op") or "eq").strip().lower()
        if op not in GRAPH_OPS:
            raise ValueError(f"unknown comparison op: {op}")
        if op != "exists" and target.get("value") is None:
            raise ValueError(f"field op {op} requires a value")
        spec["field"] = field
        spec["op"] = op
        if target.get("value") is not None:
            spec["value"] = target.get("value")
    elif kind == "delta_score":
        if target.get("value") is None:
            raise ValueError("delta_score target requires a value")
        try:
            spec["value"] = float(target["value"])
        except (TypeError, ValueError) as exc:
            raise ValueError("delta_score value must be a number") from exc
    return spec


# --------------------------------------------------------------------------- graph


def _graph_items(store: StateStore) -> list[dict[str, Any]]:
    snapshots = _snapshot_payloads(store)
    if not snapshots:
        raise ValueError("no versioned graph snapshots; run a scan first")
    versions = {
        int(row.get("version", 0) or 0): row
        for row in store.list_versions(160)
        if int(row.get("version", 0) or 0) > 0
    }
    items: list[dict[str, Any]] = []
    for snapshot in snapshots:
        version = snapshot["version"]
        delta = versions.get(version)
        items.append(
            {
                "version": version,
                "snapshot_id": snapshot["snapshot_id"],
                "snapshot_at": snapshot["snapshot_at"],
                "payload": snapshot["payload"],
                "delta": delta if delta else None,
            }
        )
    items.sort(key=lambda item: item["version"])
    return items


def _snapshot_payloads(store: StateStore) -> list[dict[str, Any]]:
    snapshot_dir = Path(store.settings.snapshot_dir)
    if not snapshot_dir.exists():
        return []
    by_version: dict[int, dict[str, Any]] = {}
    for path in snapshot_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metadata = payload.get("metadata") or {}
        version = int(metadata.get("version", 0) or 0)
        if version <= 0:
            continue
        snapshot_at = float(metadata.get("snapshot_at", 0.0) or 0.0)
        row = {
            "version": version,
            "snapshot_id": str(metadata.get("snapshot_id") or path.stem),
            "snapshot_at": snapshot_at,
            "payload": payload,
        }
        previous = by_version.get(version)
        if previous is None or snapshot_at >= previous["snapshot_at"]:
            by_version[version] = row
    return [by_version[version] for version in sorted(by_version)]


def _graph_predicate(spec: dict[str, Any]) -> Callable[[dict[str, Any]], bool]:
    kind = spec["kind"]
    if kind == "node":
        node_id = spec["id"]
        return lambda item: node_id in _node_ids(item["payload"])
    if kind == "absent_node":
        node_id = spec["id"]
        return lambda item: node_id not in _node_ids(item["payload"])
    if kind == "edge":
        edge_id = spec["id"]
        return lambda item: edge_id in _edge_ids(item["payload"])
    if kind == "delta_score":
        threshold = float(spec["value"])
        return lambda item: bool(item.get("delta")) and float(
            (item["delta"].get("score") or 0.0)
        ) >= threshold
    if kind == "significant":
        return lambda item: bool((item.get("delta") or {}).get("significant"))
    field = spec["field"]
    op = spec.get("op", "eq")
    value = spec.get("value")

    def check(item: dict[str, Any]) -> bool:
        for candidate in _field_values(item["payload"], field):
            if _compare(candidate, op, value):
                return True
        return False

    return check


def _node_ids(payload: dict[str, Any]) -> set[str]:
    return {
        str(row.get("id"))
        for row in payload.get("nodes") or []
        if row.get("id") is not None
    }


def _edge_ids(payload: dict[str, Any]) -> set[str]:
    return {
        str(row.get("id"))
        for row in payload.get("edges") or []
        if row.get("id") is not None
    }


def _field_values(payload: dict[str, Any], field: str) -> Iterable[Any]:
    for row in payload.get("nodes") or []:
        if not isinstance(row, dict):
            continue
        if field in row:
            yield row.get(field)
        features = row.get("features") or {}
        if isinstance(features, dict) and field in features:
            yield features.get(field)
    for row in payload.get("edges") or []:
        if not isinstance(row, dict):
            continue
        if field in row:
            yield row.get(field)
        features = row.get("features") or {}
        if isinstance(features, dict) and field in features:
            yield features.get(field)


def _compare(candidate: Any, op: str, value: Any) -> bool:
    if op == "exists":
        return candidate is not None
    if candidate is None:
        return False
    if op in {"eq", "neq"}:
        equal = str(candidate) == str(value)
        return equal if op == "eq" else not equal
    if op == "contains":
        return str(value) in str(candidate)
    try:
        left = float(candidate)
        right = float(value)
    except (TypeError, ValueError):
        return False
    if op == "gt":
        return left > right
    if op == "gte":
        return left >= right
    if op == "lt":
        return left < right
    if op == "lte":
        return left <= right
    return False


def _graph_row(item: dict[str, Any]) -> dict[str, Any]:
    delta = item.get("delta") or {}
    return {
        "version": item["version"],
        "snapshot_id": item["snapshot_id"],
        "snapshot_at": item["snapshot_at"],
        "stats": item["payload"].get("stats") or {},
        "delta_id": delta.get("id"),
        "delta_score": delta.get("score"),
        "significant": delta.get("significant"),
        "summary": delta.get("summary"),
    }


def _range_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "from_version": items[0]["version"],
        "to_version": items[-1]["version"],
        "count": len(items),
    }


# --------------------------------------------------------------------------- brain


def _brain_items(store: BrainStore) -> list[dict[str, Any]]:
    rows = store.list_backups()
    rows.sort(
        key=lambda row: (
            float(row.get("created_at", 0.0) or 0.0),
            0 if row.get("golden") else 1,
        )
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        try:
            payload = store.get_backup(row["id"])
        except (OSError, ValueError):
            continue
        metrics = payload.get("metrics") or {}
        topology = payload.get("topology") or {}
        items.append(
            {
                "id": row["id"],
                "label": row.get("label") or row["id"],
                "kind": row.get("kind") or "backup",
                "created_at": row.get("created_at"),
                "parent_id": row.get("parent_id"),
                "metrics": metrics,
                "topology": topology,
                "mutations": payload.get("mutations") or [],
            }
        )
    return items


def _brain_metric(item: dict[str, Any], metric: str) -> float | None:
    if metric in {"params", "hidden", "sparsity"}:
        value = (item.get("topology") or {}).get(metric)
    else:
        value = (item.get("metrics") or {}).get(metric)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _brain_row(item: dict[str, Any], metric: str) -> dict[str, Any]:
    return {
        "id": item["id"],
        "label": item["label"],
        "kind": item["kind"],
        "created_at": item["created_at"],
        "parent_id": item["parent_id"],
        "metric": metric,
        "value": _brain_metric(item, metric),
        "mutations": item.get("mutations")[:8],
    }


def _is_monotonic(values: list[bool]) -> bool:
    seen_true = False
    for value in values:
        if seen_true and not value:
            return False
        if value:
            seen_true = True
    return True


def _sequence_result(
    total: int,
    first_index: int | None,
    last_false_index: int | None,
    checks: dict[int, bool],
    monotonic: bool | None,
    message: str,
    *,
    method: str = "bisection",
) -> dict[str, Any]:
    return {
        "first_index": first_index,
        "last_false_index": last_false_index,
        "checks": [
            {"index": index, "value": checks[index]} for index in sorted(checks)
        ],
        "monotonic": monotonic,
        "method": method,
        "total": total,
        "message": message,
    }

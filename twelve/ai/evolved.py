from __future__ import annotations

import fnmatch
import math
import stat as stat_module
from pathlib import Path
from typing import Any

from ..architecture import ModuleSpec
from ..model import Node
from ..sandbox import DENIED_READ_PATTERNS
from .base import AnalysisContext, Expert, Hypothesis, Oracle, OraclePrediction


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        try:
            return float(int(value, 8)) if value.startswith("0") else float(value)
        except ValueError:
            return None
    return None


def _target_node(hypothesis: Hypothesis, context: AnalysisContext) -> Node | None:
    node_id = hypothesis.action.target_node_id
    return context.node(node_id) if node_id else None


_SENSITIVE_NAMES = {
    "passwd",
    "shadow",
    "sudoers",
    "id_rsa",
    "id_ed25519",
    "environ",
    "mem",
    "kcore",
    "authorized_keys",
}
_SENSITIVE_PREFIXES = ("/etc/", "/root/", "/.ssh/", "/proc/sys/")


def _feature_value(
    node: Node | None,
    field: str,
    *,
    path_fallback: str = "",
) -> Any:
    path = ""
    if node is not None:
        path = str(node.features.get("path") or node.label or "")
    if not path:
        path = str(path_fallback or "")
    if field == "kind":
        return node.kind if node is not None else None
    if field == "path":
        return path or None
    if field == "size:log":
        size = node.features.get("size") if node is not None else None
        if not isinstance(size, (int, float)):
            return 0.0
        return _clip(math.log1p(max(0, float(size))) / 12.0)
    if field == "path:depth":
        return _clip((len(Path(path).parts) - 1) / 10.0) if path else 0.0
    if field == "path:denied":
        return float(
            bool(path)
            and any(fnmatch.fnmatch(path, pattern) for pattern in DENIED_READ_PATTERNS)
        )
    if field == "target:sensitive_name":
        name = ""
        if node is not None:
            name = str(node.features.get("name") or "")
        name = name or (Path(path).name if path else "")
        return float(
            name in _SENSITIVE_NAMES
            or any(path.startswith(prefix) for prefix in _SENSITIVE_PREFIXES)
        )
    if field == "ctx:root_uid":
        return float(node is not None and node.features.get("uid") == 0)
    if field == "mode:user_exec":
        mode = _file_mode(node) if node is not None else None
        return float(bool(mode and mode & stat_module.S_IXUSR))
    return node.features.get(field) if node is not None else None


def _compare(value: Any, op: str, expected: Any) -> bool:
    if op == "bit_set":
        number = _as_number(value)
        bit = _as_number(expected)
        return bool(number is not None and bit is not None and int(number) & int(bit))
    if op == "in":
        return value in (expected or [])
    if op == "not_in":
        return value not in (expected or [])
    if op == "==":
        return value == expected
    if op == "!=":
        return value != expected
    number = _as_number(value)
    target = _as_number(expected)
    if number is None or target is None:
        return False
    if op == ">=":
        return number >= target
    if op == "<=":
        return number <= target
    if op == ">":
        return number > target
    if op == "<":
        return number < target
    return False


def _path_matches(path: str, prefixes: list[str]) -> bool:
    return any(path.startswith(prefix) for prefix in prefixes)


class EvolvedOracle(Oracle):
    """A generated oracle backed by a reviewed declarative template.

    The generated class only stores literals; all behaviour lives in this
    reviewed base class, so an evolved module cannot add imports, I/O or
    arbitrary code to the process.
    """

    template = ""
    params: dict[str, Any] = {}
    origin = "evolved"

    def __init__(self, spec: ModuleSpec) -> None:
        self.spec = spec
        self.id = spec.head_id
        self.name = spec.label
        self.domain = spec.domain
        self.description = spec.description
        self.target = spec.target or spec.static_key or "evolved"
        self.template = spec.template
        self.params = dict(spec.params)
        self.version = f"evolved-{spec.version}"
        self.weight = float(self.params.get("weight", 0.1))

    def metadata(self) -> dict[str, Any]:
        row = super().metadata()
        row.update(
            {
                "origin": "evolved",
                "template": self.template,
                "parameters": dict(self.params),
                "module": self.spec.to_dict(),
            }
        )
        return row

    def predict(
        self, hypothesis: Hypothesis, context: AnalysisContext
    ) -> OraclePrediction:
        node = _target_node(hypothesis, context)
        value, positive, confidence = _oracle_template(
            self.template, self.params, hypothesis, context, node
        )
        rationale = (
            self.params.get("positive")
            if positive
            else self.params.get("negative")
        ) or f"template {self.template} matched={positive}"
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value=value,
            confidence=float(self.params.get("confidence", confidence)),
            rationale=str(rationale),
            details={
                "template": self.template,
                "parameters": dict(self.params),
                "matched": positive,
            },
            score=float(self.params.get("score", 0.8 if positive else 0.2)),
        )


class EvolvedExpert(Expert):
    """A generated recon expert backed by a reviewed declarative template."""

    template = ""
    params: dict[str, Any] = {}
    origin = "evolved"

    def __init__(self, spec: ModuleSpec) -> None:
        self.spec = spec
        self.id = spec.id[len("expert_"):] if spec.id.startswith("expert_") else spec.id
        self.name = spec.label
        self.domain = spec.domain
        self.description = spec.description
        self.version = f"evolved-{spec.version}"
        self.priority = int(self.params.get("priority", 55))
        self.handles = tuple(self.params.get("handles") or ())
        self.tags = tuple(self.params.get("tags") or (spec.domain, "evolved"))
        self.template = spec.template
        self.params = dict(spec.params)

    def metadata(self) -> dict[str, Any]:
        row = super().metadata()
        row.update(
            {
                "origin": "evolved",
                "template": self.template,
                "parameters": dict(self.params),
                "module": self.spec.to_dict(),
            }
        )
        return row

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        kind = str(self.params.get("kind") or "")
        candidates = context.nodes(kind) if kind else context.nodes()
        predicate = self.params.get("predicate") or {}
        matched = [
            node
            for node in candidates
            if _node_matches(node, predicate)
        ]
        matched.sort(
            key=lambda node: float(node.features.get("risk") or 0.0), reverse=True
        )
        limit = max(1, min(8, int(self.params.get("limit", 2))))
        action = str(self.params.get("action") or "stat")
        modifier = dict(self.params.get("modifier") or {})
        result: list[Hypothesis] = []
        for index, node in enumerate(matched[:limit]):
            target = (
                self.params.get("target")
                or context.actionable_path(node)
                or node.features.get("path")
                or node.label
            )
            if not isinstance(target, str) or not target:
                continue
            result.append(
                self.make_hypothesis(
                    context,
                    title=str(self.params.get("title") or f"Inspect {node.label}"),
                    summary=str(
                        self.params.get("summary")
                        or f"Evolved module proposes {action} on {node.label}."
                    ),
                    action=action,
                    target=target,
                    target_node=node,
                    modifier=modifier,
                    tags=list(self.tags),
                    priority=self.priority - index * 4,
                )
            )
        return result


def _node_matches(node: Node, predicate: dict[str, Any]) -> bool:
    if not predicate:
        return True
    field = str(predicate.get("field") or "")
    value = _feature_value(node, field)
    return _compare(value, str(predicate.get("op") or "=="), predicate.get("value"))


def _oracle_template(
    template: str,
    params: dict[str, Any],
    hypothesis: Hypothesis,
    context: AnalysisContext,
    node: Node | None,
) -> tuple[Any, bool, float]:
    action = hypothesis.action.action
    target = hypothesis.action.target

    if template == "kind_presence":
        kinds = list(params.get("kinds") or [])
        kind = node.kind if node is not None else ""
        positive = kind in kinds
        return {"kind": kind, "expected": kinds}, positive, 0.7

    if template == "field_bucket":
        field = str(params.get("field") or "")
        value = _feature_value(node, field, path_fallback=str(target or ""))
        positive = _compare(
            value, str(params.get("op") or "=="), params.get("value")
        )
        return {
            "field": field,
            "value": value,
            "op": params.get("op"),
            "expected": params.get("value"),
        }, positive, 0.72

    if template == "path_class":
        prefixes = list(params.get("prefixes") or [])
        path = str(
            (node.features.get("path") if node is not None else None)
            or context.actionable_path(node)
            or target
            or ""
        )
        positive = _path_matches(path, prefixes)
        return {"path": path, "prefixes": prefixes}, positive, 0.68

    if template == "action_class":
        actions = list(params.get("actions") or [])
        positive = action in actions
        return {"action": action, "expected": actions}, positive, 0.9

    if template == "mutation":
        positive = action == "write"
        return {"action": action, "mutating": positive}, positive, 0.9

    return {"template": template, "action": action}, False, 0.3


def build_evolved(spec: ModuleSpec) -> Oracle | Expert:
    """Instantiate the reviewed static implementation for a module spec."""
    if spec.kind == "oracle":
        return EvolvedOracle(spec)
    return EvolvedExpert(spec)


def evolved_oracles(module_ids: set[str] | None = None) -> list[Oracle]:
    from ..architecture import MODULE_SPECS

    active = module_ids or set()
    return [
        EvolvedOracle(spec)
        for spec in MODULE_SPECS
        if spec.origin == "evolved"
        and spec.kind == "oracle"
        and spec.status == "active"
        and spec.id in active
    ]


def evolved_experts(module_ids: set[str] | None = None) -> list[Expert]:
    from ..architecture import MODULE_SPECS

    active = module_ids or set()
    return [
        EvolvedExpert(spec)
        for spec in MODULE_SPECS
        if spec.origin == "evolved"
        and spec.kind == "expert"
        and spec.status == "active"
        and spec.id in active
    ]


def _file_mode(node: Node) -> int | None:
    value = node.features.get("mode")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value:
        try:
            return int(value, 8) if value.startswith("0") else int(value)
        except ValueError:
            return None
    return None


def _is_executable(node: Node) -> bool:
    mode = _file_mode(node)
    return bool(mode and mode & (stat_module.S_IXUSR | stat_module.S_IXGRP | stat_module.S_IXOTH))

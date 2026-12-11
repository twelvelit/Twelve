from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .architecture import (
    BASE_HEAD_IDS,
    BASE_MODULE_SPECS,
    ModuleSpec,
    evolved_module_specs,
    register_module,
    unregister_module,
)
from .config import Settings


# Evolved modules are declarative. A module names a reviewed template and a
# bounded parameter object; all executable behaviour lives in
# ``twelve/ai/evolved.py``. The LLM never writes code, and the generated source
# file below is a literal, auditable mirror of the spec.
MODULE_ID_RE = re.compile(r"^(oracle|expert)_[a-z0-9_]{2,48}$")
_MODULE_FIELDS = (
    "require_success",
    "kind_in",
    "action_in",
    "mutating",
    "feature",
    "op",
    "value",
)
_ORACLE_TEMPLATES = {
    "kind_presence",
    "field_bucket",
    "path_class",
    "action_class",
    "mutation",
}
_EXPERT_TEMPLATES = {"predicate_recon", "kind_recon", "path_recon"}
_OPS = {">=", "<=", ">", "<", "==", "!=", "bit_set"}
_PREDICATE_FIELDS = {
    "kind",
    "path",
    "name",
    "size",
    "mode",
    "uid",
    "gid",
    "depth",
    "suffix",
    "suid",
    "sgid",
    "sticky",
}
_BUCKET_FIELDS = {
    "path:denied",
    "path:outside",
    "path:depth",
    "size:log",
    "target:sensitive_name",
    "ctx:root_uid",
}


@dataclass(frozen=True)
class ModuleCandidate:
    """A reviewed, deterministic proposal that a caller may promote."""

    id: str
    kind: str
    label: str
    domain: str
    description: str
    template: str
    params: dict[str, Any]
    label_rule: dict[str, Any]
    target: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "domain": self.domain,
            "description": self.description,
            "template": self.template,
            "params": dict(self.params),
            "label_rule": dict(self.label_rule),
            "target": self.target,
        }


MODULE_CANDIDATES: tuple[ModuleCandidate, ...] = (
    # ------------------------------------------------------------- oracles
    ModuleCandidate(
        id="oracle_denied_surface",
        kind="oracle",
        label="Denied surface",
        domain="policy",
        description=(
            "Predicts whether a target sits on a denied policy surface, i.e. a "
            "path matched by the sandbox deny-list rather than an ordinary file."
        ),
        template="field_bucket",
        params={
            "field": "path:denied",
            "op": ">=",
            "value": 1.0,
            "confidence": 0.72,
        },
        label_rule={
            "feature": "path:denied",
            "op": ">=",
            "value": 1.0,
            "require_success": False,
        },
        target="denied_surface",
    ),
    ModuleCandidate(
        id="oracle_large_artifact",
        kind="oracle",
        label="Large artifact",
        domain="size",
        description=(
            "Predicts whether a target is a large artifact whose read or hash "
            "is materially more expensive than a small metadata lookup."
        ),
        template="field_bucket",
        params={
            "field": "size:log",
            "op": ">=",
            "value": 0.7,
            "confidence": 0.68,
        },
        label_rule={"feature": "size:log", "op": ">=", "value": 0.7},
        target="large_artifact",
    ),
    ModuleCandidate(
        id="oracle_exec_surface",
        kind="oracle",
        label="Exec surface",
        domain="action",
        description=(
            "Isolates execution-shaped actions so the agent can separate a "
            "read-only probe from a command that leaves the filesystem layer."
        ),
        template="action_class",
        params={"actions": ["exec"], "confidence": 0.85},
        label_rule={"action_in": ["exec"], "require_success": False},
        target="exec_surface",
    ),
    ModuleCandidate(
        id="oracle_deep_path",
        kind="oracle",
        label="Deep path",
        domain="path",
        description=(
            "Flags targets nested deeply below an allowed root, where a "
            "recursive walk or search becomes structurally expensive."
        ),
        template="field_bucket",
        params={
            "field": "path:depth",
            "op": ">=",
            "value": 0.4,
            "confidence": 0.65,
        },
        label_rule={"feature": "path:depth", "op": ">=", "value": 0.4},
        target="deep_path",
    ),
    # ------------------------------------------------------------- experts
    ModuleCandidate(
        id="expert_executable_recon",
        kind="expert",
        label="Executable value",
        domain="hardening",
        description=(
            "Reconnaissance expert for executable files: it proposes a "
            "deterministic stat pass over files carrying execute bits."
        ),
        template="predicate_recon",
        params={
            "kind": "file",
            "predicate": {"field": "mode", "op": "bit_set", "value": 0o111},
            "action": "stat",
            "limit": 3,
            "priority": 52,
            "handles": ["file"],
            "title": "Inspect executable",
            "summary": "Executable file selected for defensive review.",
        },
        label_rule={
            "kind_in": ["file"],
            "feature": "mode:user_exec",
            "op": ">=",
            "value": 1.0,
        },
    ),
    ModuleCandidate(
        id="expert_large_file_recon",
        kind="expert",
        label="Large file value",
        domain="size",
        description=(
            "Reconnaissance expert for large regular files, where size itself "
            "is a risk and cost signal for later hashing or content review."
        ),
        template="predicate_recon",
        params={
            "kind": "file",
            "predicate": {"field": "size", "op": ">=", "value": 1_000_000},
            "action": "stat",
            "limit": 2,
            "priority": 48,
            "handles": ["file"],
            "title": "Inspect large file",
            "summary": "Large file selected by the evolved size expert.",
        },
        label_rule={"kind_in": ["file"], "feature": "size:log", "op": ">=", "value": 0.7},
    ),
    ModuleCandidate(
        id="expert_socket_recon",
        kind="expert",
        label="Socket value",
        domain="network",
        description=(
            "Reconnaissance expert for live sockets: it reads socket metadata "
            "so the agent can price network-facing graph nodes."
        ),
        template="kind_recon",
        params={
            "kind": "socket",
            "action": "stat",
            "limit": 2,
            "priority": 50,
            "handles": ["socket"],
            "title": "Inspect socket",
            "summary": "Live socket selected for network review.",
        },
        label_rule={"kind_in": ["socket"], "require_success": False},
    ),
)

CANDIDATE_BY_ID: dict[str, ModuleCandidate] = {
    candidate.id: candidate for candidate in MODULE_CANDIDATES
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_module(spec: ModuleSpec) -> dict[str, Any]:
    """Deterministic acceptance gates for an evolved module.

    The check is pure: it never imports generated code, never executes the
    module and never asks the LLM. A candidate is valid only when all gates
    pass, which is what allows promotion to write the module into the registry.
    """
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    checks["id_shape"] = bool(MODULE_ID_RE.match(spec.id))
    if not checks["id_shape"]:
        reasons.append("id must match oracle_*/expert_* lowercase identifier")
    checks["head_id_shape"] = bool(MODULE_ID_RE.match(spec.head_id))
    if not checks["head_id_shape"]:
        reasons.append("head_id must match oracle_*/expert_* lowercase identifier")
    prefix_kind = "oracle" if spec.id.startswith("oracle_") else "expert"
    checks["kind_matches_id"] = spec.kind == prefix_kind
    if not checks["kind_matches_id"]:
        reasons.append(f"kind {spec.kind!r} does not match id prefix {prefix_kind!r}")
    checks["origin_evolved"] = spec.origin == "evolved"
    if not checks["origin_evolved"]:
        reasons.append("only evolved modules may be promoted")
    checks["status"] = spec.status in {"active", "disabled"}
    if not checks["status"]:
        reasons.append("unknown module status")
    checks["base_collision"] = spec.id not in {
        base.id for base in BASE_MODULE_SPECS
    } and spec.head_id not in BASE_HEAD_IDS
    if not checks["base_collision"]:
        reasons.append("module collides with an immutable base head")
    checks["label"] = bool(spec.label.strip())
    checks["description"] = len(spec.description.strip()) >= 24
    if not checks["description"]:
        reasons.append("description must be a concrete sentence")
    checks["template"] = (
        spec.template in _ORACLE_TEMPLATES
        if spec.kind == "oracle"
        else spec.template in _EXPERT_TEMPLATES
    )
    if not checks["template"]:
        reasons.append(f"unknown {spec.kind} template: {spec.template}")
    params_ok, params_reason = _validate_params(spec)
    checks["params"] = params_ok
    if not params_ok:
        reasons.append(params_reason)
    rule_ok, rule_reason = _validate_label_rule(spec.label_rule)
    checks["label_rule"] = rule_ok
    if not rule_ok:
        reasons.append(rule_reason)
    source_ok, source_reason = _validate_source(materialize_source(spec))
    checks["source"] = source_ok
    if not source_ok:
        reasons.append(source_reason)
    return {"ok": all(checks.values()), "checks": checks, "reasons": reasons}


def _validate_params(spec: ModuleSpec) -> tuple[bool, str]:
    params = spec.params
    if not isinstance(params, dict):
        return False, "params must be an object"
    if spec.template in {"kind_presence"}:
        kinds = params.get("kinds")
        if not isinstance(kinds, list) or not kinds:
            return False, "kind_presence requires a non-empty kinds list"
        if not set(kinds) <= {"file", "dir", "process", "socket", "mount", "user"}:
            return False, "kind_presence contains an unknown node kind"
    if spec.template == "field_bucket":
        field = params.get("field")
        if field not in _BUCKET_FIELDS:
            return False, f"field_bucket field must be one of {sorted(_BUCKET_FIELDS)}"
        if params.get("op") not in _OPS:
            return False, "field_bucket op is not supported"
        if not isinstance(params.get("value"), (int, float, bool)):
            return False, "field_bucket value must be numeric"
    if spec.template == "path_class":
        prefixes = params.get("prefixes")
        if not isinstance(prefixes, list) or not prefixes:
            return False, "path_class requires a non-empty prefixes list"
        if not all(isinstance(item, str) and item.startswith("/") for item in prefixes):
            return False, "path_class prefixes must be absolute paths"
    if spec.template == "action_class":
        actions = params.get("actions")
        if not isinstance(actions, list) or not actions:
            return False, "action_class requires a non-empty actions list"
        if not set(actions) <= _allowed_actions():
            return False, "action_class contains an unknown primitive"
    if spec.kind == "expert":
        kind = params.get("kind", "")
        if kind and kind not in {"file", "dir", "process", "socket", "mount", "user"}:
            return False, "expert kind is unknown"
        if params.get("action") not in _allowed_actions():
            return False, "expert action is not an allowed primitive"
        if params.get("action") in {"exec", "write"}:
            return False, "evolved experts may only propose read-only primitives"
        if params.get("modifier"):
            return False, "evolved experts may not carry write modifiers"
        predicate = params.get("predicate")
        if predicate is not None:
            if not isinstance(predicate, dict):
                return False, "predicate must be an object"
            if predicate.get("field") not in _PREDICATE_FIELDS:
                return False, "predicate field is not supported"
            if predicate.get("op") not in _OPS:
                return False, "predicate op is not supported"
        limit = params.get("limit", 2)
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 8:
            return False, "expert limit must be 1..8"
        priority = params.get("priority", 55)
        if not isinstance(priority, int) or isinstance(priority, bool) or not 1 <= priority <= 100:
            return False, "expert priority must be 1..100"
        handles = params.get("handles") or []
        if not isinstance(handles, list):
            return False, "expert handles must be a list"
    return True, ""


def _validate_label_rule(rule: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(rule, dict) or not rule:
        return False, "label_rule must be a non-empty object"
    unknown = set(rule) - set(_MODULE_FIELDS)
    if unknown:
        return False, f"unsupported label_rule keys: {sorted(unknown)}"
    if "op" in rule and rule.get("op") not in _OPS:
        return False, "label_rule op is not supported"
    if "feature" in rule:
        from .brain.features import FEATURE_NAMES

        if rule.get("feature") not in FEATURE_NAMES:
            return False, "label_rule feature is not in the immutable feature schema"
        if "value" not in rule:
            return False, "label_rule feature requires a value"
    if "kind_in" in rule and not set(rule.get("kind_in") or []) <= {
        "file",
        "dir",
        "process",
        "socket",
        "mount",
        "user",
    }:
        return False, "label_rule kind_in contains an unknown kind"
    if "action_in" in rule and not set(rule.get("action_in") or []) <= _allowed_actions():
        return False, "label_rule action_in contains an unknown primitive"
    return True, ""


def _allowed_actions() -> set[str]:
    from .ai.base import ALLOWED_ACTIONS

    return set(ALLOWED_ACTIONS)


# ---------------------------------------------------------------------------
# Auditable source materialisation
# ---------------------------------------------------------------------------
def materialize_source(spec: ModuleSpec) -> str:
    """Render a literal, import-safe source mirror of a module spec.

    The intent is reviewability, not execution: Twelve never imports this
    file. It contains only a reviewed base class and literal attributes, so a
    human (or an auditor) can read the exact concept that was promoted.
    """
    base = "EvolvedOracle" if spec.kind == "oracle" else "EvolvedExpert"
    params = repr(spec.params)
    rule = repr(spec.label_rule)
    label = repr(spec.label)
    description = repr(spec.description)
    digest = hashlib.sha256(
        (spec.id + json.dumps(spec.to_dict(), sort_keys=True)).encode("utf-8")
    ).hexdigest()[:12]
    return f'''"""Evolved {spec.kind} module {spec.id} (audit digest {digest}).

Generated by the Twelve module foundry. This file is a declarative mirror of
the persisted module spec; it is never imported at runtime. The live object is
built from the reviewed base class in ``twelve/ai/evolved.py``.
"""

from twelve.ai.evolved import {base}


class EvolvedModule({base}):
    module_id = {spec.id!r}
    head_id = {spec.head_id!r}
    kind = {spec.kind!r}
    label = {label}
    domain = {spec.domain!r}
    description = {description}
    template = {spec.template!r}
    params = {params}
    label_rule = {rule}
    version = {int(spec.version)}
'''


def _validate_source(source: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"generated source does not parse: {exc}"
    imports = {
        "twelve.ai.evolved": {"EvolvedOracle", "EvolvedExpert"},
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            return False, "generated source may not use plain imports"
        if isinstance(node, ast.ImportFrom):
            names = imports.get(node.module or "")
            if names is None:
                return False, f"generated source imports from {node.module!r}"
            if not {alias.name for alias in node.names} <= names:
                return False, "generated source imports an unknown symbol"
        if isinstance(node, ast.Call):
            return False, "generated source may not call anything"
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef, ast.Lambda)):
            return False, "generated source may not define functions"
        if isinstance(node, (ast.With, ast.AsyncWith, ast.Try)):
            return False, "generated source may not use runtime blocks"
    return True, ""


# ---------------------------------------------------------------------------
# Persistence + registry loading
# ---------------------------------------------------------------------------
class ModuleStore:
    """Append-only version chain for evolved, code-backed modules."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = Path(settings.runtime_dir) / "evolution" / "modules"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = threading.RLock()

    # ------------------------------------------------------------- internals
    def _index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"modules": {}}
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"modules": {}}
        if not isinstance(payload, dict):
            return {"modules": {}}
        payload.setdefault("modules", {})
        return payload

    def _write_index(self, payload: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    # ------------------------------------------------------------- public API
    def list(self) -> list[dict[str, Any]]:
        index = self._index()
        rows: list[dict[str, Any]] = []
        for module_id, row in sorted((index.get("modules") or {}).items()):
            rows.append(
                {
                    "id": module_id,
                    "version": row.get("version"),
                    "status": row.get("status"),
                    "updated_at": row.get("updated_at"),
                    "spec": row.get("spec") or {},
                    "audit": row.get("audit") or {},
                }
            )
        return rows

    def versions(self, module_id: str) -> list[dict[str, Any]]:
        if not MODULE_ID_RE.match(module_id):
            raise ValueError("invalid module id")
        directory = self.root / module_id
        if not directory.exists():
            return []
        rows: list[dict[str, Any]] = []
        for path in sorted(directory.glob("v*.json")):
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return rows

    def save(
        self,
        spec: ModuleSpec,
        *,
        audit: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        validation = validate_module(spec)
        if not validation["ok"]:
            raise ValueError("module failed deterministic validation: " + "; ".join(validation["reasons"]))
        with self._lock:
            index = self._index()
            previous = int(
                ((index["modules"].get(spec.id) or {}).get("version") or 0)
            )
            version = max(previous + 1, int(spec.version or 1))
            stored = ModuleSpec(
                **{**spec.to_dict(), "version": version}
            )
            directory = self.root / stored.id
            directory.mkdir(parents=True, exist_ok=True)
            source = materialize_source(stored)
            source_path = directory / "module.py"
            source_tmp = directory / "module.py.tmp"
            source_tmp.write_text(source, encoding="utf-8")
            os.replace(source_tmp, source_path)
            record = {
                "created_at": time.time(),
                "spec": stored.to_dict(),
                "audit": audit or {},
                "provenance": provenance or {},
                "source": str(source_path),
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "validation": validation,
            }
            path = directory / f"v{version:04d}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            index["modules"][stored.id] = {
                "version": version,
                "status": stored.status,
                "spec": stored.to_dict(),
                "audit": audit or {},
                "updated_at": time.time(),
            }
            self._write_index(index)
            register_module(stored)
            return record

    def set_status(self, module_id: str, status: str) -> dict[str, Any]:
        if status not in {"active", "disabled"}:
            raise ValueError(f"unknown module status: {status}")
        with self._lock:
            index = self._index()
            row = index["modules"].get(module_id)
            if row is None:
                raise KeyError(module_id)
            spec = ModuleSpec.from_dict({**row["spec"], "status": status})
            spec = ModuleSpec(**{**spec.to_dict(), "version": int(row["version"]) + 1})
            return self.save(spec, audit=row.get("audit"), provenance={"action": "status"})

    def load(self) -> list[ModuleSpec]:
        loaded: list[ModuleSpec] = []
        with self._lock:
            for module_id, row in sorted((self._index().get("modules") or {}).items()):
                if row.get("status") not in {"active", "disabled"}:
                    continue
                try:
                    spec = ModuleSpec.from_dict(row.get("spec") or {})
                except (KeyError, TypeError, ValueError):
                    continue
                validation = validate_module(spec)
                if not validation["ok"]:
                    continue
                register_module(spec)
                loaded.append(spec)
        return loaded


def load_modules(settings: Settings) -> list[ModuleSpec]:
    return ModuleStore(settings).load()


def propose(candidate_id: str, *, version: int = 1) -> ModuleSpec:
    candidate = CANDIDATE_BY_ID.get(candidate_id)
    if candidate is None:
        raise ValueError(f"unknown module candidate: {candidate_id}")
    return ModuleSpec(
        id=candidate.id,
        head_id=candidate.id,
        kind=candidate.kind,
        label=candidate.label,
        domain=candidate.domain,
        description=candidate.description,
        static_key=candidate.template,
        target=candidate.target,
        origin="evolved",
        template=candidate.template,
        params=dict(candidate.params),
        label_rule=dict(candidate.label_rule),
        status="active",
        version=version,
    )


def build_module(
    *,
    module_id: str,
    kind: str,
    label: str,
    domain: str,
    description: str,
    template: str,
    params: dict[str, Any],
    label_rule: dict[str, Any],
    target: str = "",
    version: int = 1,
) -> ModuleSpec:
    """Build a parameterised module and reject it if any gate fails.

    This is the low-level foundry entry point used when a caller wants a
    concrete concept (for example a different path class or action class)
    instead of one of the reviewed named candidates. The resulting spec still
    has to pass :func:`validate_module` before it can be promoted.
    """
    spec = ModuleSpec(
        id=module_id,
        head_id=module_id,
        kind=kind,
        label=label,
        domain=domain,
        description=description,
        static_key=template,
        target=target,
        origin="evolved",
        template=template,
        params=dict(params),
        label_rule=dict(label_rule),
        status="active",
        version=version,
    )
    validation = validate_module(spec)
    if not validation["ok"]:
        raise ValueError("module rejected: " + "; ".join(validation["reasons"]))
    return spec


def probe(spec: ModuleSpec) -> dict[str, Any]:
    """Instantiate a candidate outside the brain and report what it would add."""
    from .ai.evolved import build_evolved

    implementation = build_evolved(spec)
    metadata = implementation.metadata()
    return {
        "ok": True,
        "module": spec.to_dict(),
        "implementation": {
            "class": type(implementation).__name__,
            "id": metadata.get("id"),
            "kind": spec.kind,
            "target": metadata.get("target"),
            "weight": metadata.get("weight"),
        },
    }


def promote(
    settings: Settings,
    spec: ModuleSpec,
    *,
    audit: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate, probe and persist one module through the deterministic gates."""
    validation = validate_module(spec)
    if not validation["ok"]:
        raise ValueError("module rejected: " + "; ".join(validation["reasons"]))
    probe_result = probe(spec)
    record = ModuleStore(settings).save(
        spec,
        audit=audit or {},
        provenance={"probe": probe_result, **(provenance or {})},
    )
    return {
        "ok": True,
        "record": record,
        "validation": validation,
        "probe": probe_result,
        "module": spec.to_dict(),
    }


def candidates() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in MODULE_CANDIDATES:
        spec = propose(candidate.id)
        validation = validate_module(spec)
        rows.append(
            {
                **candidate.to_dict(),
                "head_id": candidate.id,
                "valid": validation["ok"],
                "validation": validation,
                "registered": bool(
                    any(row.id == candidate.id for row in evolved_module_specs())
                ),
            }
        )
    return rows


def status(settings: Settings) -> dict[str, Any]:
    return {
        "candidates": candidates(),
        "persisted": ModuleStore(settings).list(),
        "registered": [spec.to_dict() for spec in evolved_module_specs()],
        "base_modules": [spec.to_dict() for spec in BASE_MODULE_SPECS],
        "invariants": [
            "generated modules are declarative and never imported at runtime",
            "base feature indices 0..51 are immutable",
            "a module adds one static expert/oracle and, on acceptance, one neural head",
            "LLM audit is advisory; deterministic gates decide promotion",
            "modules cannot change the sandbox policy or execute arbitrary code",
        ],
    }


def reset_dynamic() -> None:
    for spec in list(evolved_module_specs()):
        unregister_module(spec.id)

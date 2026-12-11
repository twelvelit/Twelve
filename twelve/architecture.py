from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Immutable base head set (Golden Base v1)
# ---------------------------------------------------------------------------
BASE_EXPERT_IDS: tuple[str, ...] = (
    "privilege_recon",
    "process_recon",
    "net_recon",
    "fs_recon",
    "mount_recon",
    "system_recon",
)
BASE_ORACLE_IDS: tuple[str, ...] = (
    "oracle_applicability",
    "oracle_exit",
    "oracle_delta",
    "oracle_similarity",
    "oracle_chain",
)
BASE_EXPERT_HEAD_IDS: tuple[str, ...] = tuple(
    f"expert_{expert_id}" for expert_id in BASE_EXPERT_IDS
)
BASE_ORACLE_HEAD_IDS: tuple[str, ...] = BASE_ORACLE_IDS
BASE_HEAD_IDS: tuple[str, ...] = BASE_EXPERT_HEAD_IDS + BASE_ORACLE_HEAD_IDS

BASE_HEAD_LABELS: dict[str, str] = {
    "expert_privilege_recon": "Privilege value",
    "expert_process_recon": "Process value",
    "expert_net_recon": "Network value",
    "expert_fs_recon": "Filesystem value",
    "expert_mount_recon": "Mount value",
    "expert_system_recon": "System value",
    "oracle_applicability": "Applicability",
    "oracle_exit": "Exit success",
    "oracle_delta": "Graph delta",
    "oracle_similarity": "Pattern similarity",
    "oracle_chain": "Goal value",
}

BASE_HEAD_KIND: dict[str, str] = {
    **{head: "expert" for head in BASE_EXPERT_HEAD_IDS},
    **{head: "oracle" for head in BASE_ORACLE_HEAD_IDS},
}


# ---------------------------------------------------------------------------
# Architectural modules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModuleSpec:
    """A reviewable architectural module.

    Base modules are hand-written and live in :data:`BASE_MODULE_SPECS`.
    Evolved modules are generated from the reviewed templates in
    ``twelve/evolution.py``, materialised as small declarative classes and
    stored under ``.twelve/evolution/modules``. A module always adds exactly
    one static expert/oracle and one neural head. The same spec is used by the
    static AI layer, the neural network, the dataset labeler and the LLM
    usefulness audit.

    ``template`` and ``params`` describe the safe static implementation;
    ``label_rule`` describes the deterministic supervision signal. Evolved
    modules are declarative: the LLM never writes code and generated source is
    restricted to literal class attributes.
    """

    id: str
    head_id: str
    kind: str  # "expert" | "oracle"
    label: str
    domain: str
    description: str
    static_key: str
    target: str = ""
    origin: str = "base"
    template: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    label_rule: dict[str, Any] = field(default_factory=dict)
    status: str = "active"
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "head_id": self.head_id,
            "kind": self.kind,
            "label": self.label,
            "domain": self.domain,
            "description": self.description,
            "static_key": self.static_key,
            "target": self.target,
            "origin": self.origin,
            "template": self.template,
            "params": dict(self.params),
            "label_rule": dict(self.label_rule),
            "status": self.status,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModuleSpec":
        return cls(
            id=str(payload["id"]),
            head_id=str(payload.get("head_id") or payload["id"]),
            kind=str(payload.get("kind") or "oracle"),
            label=str(payload.get("label") or payload["id"]),
            domain=str(payload.get("domain") or "evolved"),
            description=str(payload.get("description") or ""),
            static_key=str(payload.get("static_key") or payload.get("template") or ""),
            target=str(payload.get("target") or ""),
            origin=str(payload.get("origin") or "evolved"),
            template=str(payload.get("template") or ""),
            params=dict(payload.get("params") or {}),
            label_rule=dict(payload.get("label_rule") or {}),
            status=str(payload.get("status") or "active"),
            version=int(payload.get("version") or 1),
        )


BASE_MODULE_SPECS: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        id="oracle_cost",
        head_id="oracle_cost",
        kind="oracle",
        label="Cost class",
        domain="cost",
        description=(
            "Separates cheap atomic primitives (stat/hash/small read) from "
            "expensive or mutating ones (exec/search/large read/write)."
        ),
        static_key="cost",
        target="cost_class",
    ),
    ModuleSpec(
        id="expert_hardening_recon",
        head_id="expert_hardening_recon",
        kind="expert",
        label="Hardening value",
        domain="hardening",
        description=(
            "Dedicated posture expert: sensitive paths, writable file modes, "
            "executables and content fingerprints for defensive review."
        ),
        static_key="hardening",
    ),
    ModuleSpec(
        id="oracle_delta_activity",
        head_id="oracle_delta_activity",
        kind="oracle",
        label="Delta activity",
        domain="delta",
        description=(
            "Predicts whether a graph transition contains meaningful, "
            "security-relevant or structurally interesting change rather than "
            "idle churn."
        ),
        static_key="delta_activity",
        target="delta_activity",
    ),
)

MODULE_SPECS: list[ModuleSpec] = list(BASE_MODULE_SPECS)
MODULE_BY_ID: dict[str, ModuleSpec] = {spec.id: spec for spec in MODULE_SPECS}
MODULE_BY_HEAD: dict[str, ModuleSpec] = {spec.head_id: spec for spec in MODULE_SPECS}

ALL_HEAD_IDS: list[str] = list(BASE_HEAD_IDS) + [
    spec.head_id for spec in MODULE_SPECS
]

HEAD_LABELS: dict[str, str] = {
    **BASE_HEAD_LABELS,
    **{spec.head_id: spec.label for spec in MODULE_SPECS},
}
HEAD_KIND: dict[str, str] = {
    **BASE_HEAD_KIND,
    **{spec.head_id: spec.kind for spec in MODULE_SPECS},
}


def _drop_head(head_id: str) -> None:
    while head_id in ALL_HEAD_IDS:
        ALL_HEAD_IDS.remove(head_id)
    HEAD_LABELS.pop(head_id, None)
    HEAD_KIND.pop(head_id, None)
    MODULE_BY_HEAD.pop(head_id, None)


def register_module(spec: ModuleSpec, *, replace: bool = True) -> ModuleSpec:
    """Register an evolved module in the process-wide registry.

    The registry deliberately remains process-wide: the static AI, the neural
    brain and the dataset labeler all import these names. ``reset_registry``
    restores the reviewed base set for isolation in tests.
    """
    if not spec.id or not spec.head_id:
        raise ValueError("module requires id and head_id")
    if spec.kind not in {"expert", "oracle"}:
        raise ValueError(f"unknown module kind: {spec.kind}")
    if spec.status not in {"active", "disabled"}:
        raise ValueError(f"unknown module status: {spec.status}")
    existing = MODULE_BY_ID.get(spec.id)
    if existing is not None and not replace:
        return existing
    if existing is not None and existing.head_id != spec.head_id:
        _drop_head(existing.head_id)
    head_owner = MODULE_BY_HEAD.get(spec.head_id)
    if head_owner is not None and head_owner.id != spec.id:
        raise ValueError(
            f"head {spec.head_id} already belongs to module {head_owner.id}"
        )
    if existing is None:
        MODULE_SPECS.append(spec)
    else:
        index = MODULE_SPECS.index(existing)
        MODULE_SPECS[index] = spec
    MODULE_BY_ID[spec.id] = spec
    MODULE_BY_HEAD[spec.head_id] = spec
    if spec.head_id not in ALL_HEAD_IDS:
        ALL_HEAD_IDS.append(spec.head_id)
    HEAD_LABELS[spec.head_id] = spec.label
    HEAD_KIND[spec.head_id] = spec.kind
    return spec


def unregister_module(module_id: str) -> None:
    spec = MODULE_BY_ID.pop(module_id, None)
    if spec is None:
        return
    try:
        MODULE_SPECS.remove(spec)
    except ValueError:
        pass
    _drop_head(spec.head_id)


def reset_registry() -> None:
    """Restore the reviewed base module set (tests and process reload)."""
    for spec in list(MODULE_SPECS):
        if spec.id not in {base.id for base in BASE_MODULE_SPECS}:
            unregister_module(spec.id)
    for base in BASE_MODULE_SPECS:
        register_module(base)


def all_module_specs() -> list[ModuleSpec]:
    return list(MODULE_SPECS)


def evolved_module_specs() -> list[ModuleSpec]:
    return [spec for spec in MODULE_SPECS if spec.origin == "evolved"]


def active_modules(head_ids: Iterable[str]) -> list[ModuleSpec]:
    active = set(head_ids)
    return [spec for spec in MODULE_SPECS if spec.head_id in active]


def pending_modules(head_ids: Iterable[str]) -> list[ModuleSpec]:
    active = set(head_ids)
    return [
        spec
        for spec in MODULE_SPECS
        if spec.head_id not in active and spec.status == "active"
    ]


def architecture_info(head_ids: Iterable[str]) -> dict[str, object]:
    heads = list(head_ids)
    modules = active_modules(heads)
    version = "arch-1" if not modules else "arch-1+" + "+".join(
        spec.id for spec in modules
    )
    return {
        "version": version,
        "modules": [spec.id for spec in modules],
        "heads": heads,
        "pending": [spec.id for spec in pending_modules(heads)],
    }

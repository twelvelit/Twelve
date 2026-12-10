from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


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
    """A pre-built, reviewable architectural module.

    Architectural evolution may *select* one of these modules; it never writes
    or invents code at runtime. A module adds one static expert/oracle and one
    neural head. The same spec is used by the static AI layer, the neural
    network, the dataset labeler and the LLM usefulness audit.
    """

    id: str
    head_id: str
    kind: str  # "expert" | "oracle"
    label: str
    domain: str
    description: str
    static_key: str
    target: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "head_id": self.head_id,
            "kind": self.kind,
            "label": self.label,
            "domain": self.domain,
            "description": self.description,
            "static_key": self.static_key,
            "target": self.target,
        }


MODULE_SPECS: tuple[ModuleSpec, ...] = (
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

MODULE_BY_ID: dict[str, ModuleSpec] = {spec.id: spec for spec in MODULE_SPECS}
MODULE_BY_HEAD: dict[str, ModuleSpec] = {spec.head_id: spec for spec in MODULE_SPECS}

ALL_HEAD_IDS: tuple[str, ...] = BASE_HEAD_IDS + tuple(
    spec.head_id for spec in MODULE_SPECS
)

HEAD_LABELS: dict[str, str] = {
    **BASE_HEAD_LABELS,
    **{spec.head_id: spec.label for spec in MODULE_SPECS},
}
HEAD_KIND: dict[str, str] = {
    **BASE_HEAD_KIND,
    **{spec.head_id: spec.kind for spec in MODULE_SPECS},
}


def active_modules(head_ids: Iterable[str]) -> list[ModuleSpec]:
    active = set(head_ids)
    return [spec for spec in MODULE_SPECS if spec.head_id in active]


def pending_modules(head_ids: Iterable[str]) -> list[ModuleSpec]:
    active = set(head_ids)
    return [spec for spec in MODULE_SPECS if spec.head_id not in active]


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

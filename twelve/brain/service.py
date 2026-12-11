from __future__ import annotations

import math
import random
import threading
import time
from pathlib import Path
from typing import Any

from ..architecture import (
    ALL_HEAD_IDS,
    HEAD_KIND,
    HEAD_LABELS,
    MODULE_BY_HEAD,
    MODULE_SPECS,
    ModuleSpec,
    active_modules,
    architecture_info,
    pending_modules,
)
from ..bisect import bisect_brain
from ..config import Settings
from ..sandbox import Sandbox
from .. import evolution as module_foundry
from .. import primitives as primitive_foundry
from . import llm_audit
from .dataset import Dataset, build_datasets
from .features import FEATURE_GROUPS, FEATURE_NAMES, default_probe, extract_features
from .network import Brain
from .store import (
    GOLDEN_ID,
    QUARANTINE_CATEGORIES,
    BrainStore,
    quarantine_summary,
)
from .trainer import evaluate, train_network


class BrainService:
    """Training, inference, structural evolution and blind audit."""

    def __init__(self, settings: Settings, sandbox: Sandbox) -> None:
        self.settings = settings
        self.sandbox = sandbox
        self.store = BrainStore(settings)
        self._lock = threading.RLock()
        self._dataset_cache: dict[
            tuple[Any, ...],
            tuple[Dataset, Dataset, Dataset],
        ] = {}

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        current = self.store.current()
        golden = self.store.golden()
        metrics = current.get("metrics") or {}
        return {
            "current_id": current.get("id"),
            "golden_id": golden.get("id", GOLDEN_ID),
            "kind": current.get("kind"),
            "label": current.get("label"),
            "created_at": current.get("created_at"),
            "trained": bool(metrics.get("trained")),
            "efficiency": metrics.get("efficiency", 0.0),
            "accuracy": metrics.get("accuracy", 0.0),
            "blind_accuracy": metrics.get("blind_accuracy", 0.0),
            "loss": metrics.get("loss", 0.0),
            "calibration_error": metrics.get("calibration_error", 0.0),
            "topology": current.get("topology") or {},
            "architecture": current.get("architecture") or {},
            "training": bool(current.get("training")),
            "mutations": len(current.get("mutations") or []),
            "backups": len(self.store.list_backups()),
            "quarantine": len(self.store.list_quarantine(400)),
            "events": len(self.store.events(200)),
            "deltas": self._delta_signature()[0],
            "golden": {
                "id": golden.get("id", GOLDEN_ID),
                "efficiency": (golden.get("metrics") or {}).get("efficiency", 0.0),
                "accuracy": (golden.get("metrics") or {}).get("accuracy", 0.0),
                "blind_accuracy": (golden.get("metrics") or {}).get("blind_accuracy", 0.0),
                "topology": golden.get("topology") or {},
            },
        }

    # ------------------------------------------------------------------ model
    def model(self) -> dict[str, Any]:
        with self._lock:
            current = self.store.current()
            brain = Brain.from_dict(current)
        probe = default_probe(self.settings)
        hidden, outputs = brain.forward(probe)
        metrics = current.get("metrics") or {}
        per_head = metrics.get("per_head") or {}
        blind_per_head = metrics.get("blind_per_head") or {}

        neurons: list[dict[str, Any]] = []
        for index in range(brain.hidden):
            incoming = [
                {
                    "feature": FEATURE_NAMES[feature],
                    "index": feature,
                    "weight": round(brain.W1[index][feature], 6),
                }
                for feature in range(brain.input_dim)
            ]
            incoming.sort(key=lambda row: abs(row["weight"]), reverse=True)
            outgoing = {
                head: round(brain.W2[head_index][index], 6)
                for head_index, head in enumerate(brain.head_ids)
            }
            neurons.append(
                {
                    "id": f"neuron_{index}",
                    "index": index,
                    "kind": "neuron",
                    "label": f"N{index}",
                    "bias": round(brain.b1[index], 6),
                    "activation": round(hidden[index], 6),
                    "incoming": incoming,
                    "incoming_norm": round(
                        math.sqrt(sum(value * value for value in brain.W1[index])), 6
                    ),
                    "outgoing": outgoing,
                }
            )

        heads: list[dict[str, Any]] = []
        for head_index, head in enumerate(brain.head_ids):
            weights = [
                {
                    "neuron": f"neuron_{neuron}",
                    "index": neuron,
                    "weight": round(brain.W2[head_index][neuron], 6),
                }
                for neuron in range(brain.hidden)
            ]
            weights.sort(key=lambda row: abs(row["weight"]), reverse=True)
            spec = MODULE_BY_HEAD.get(head)
            heads.append(
                {
                    "id": head,
                    "kind": HEAD_KIND.get(head, "head"),
                    "label": HEAD_LABELS.get(head, head),
                    "module_id": spec.id if spec else None,
                    "module": spec.to_dict() if spec else None,
                    "bias": round(brain.b2[head_index], 6),
                    "activation": round(outputs[head], 6),
                    "weights": weights,
                    "metrics": per_head.get(head) or {},
                    "blind_metrics": blind_per_head.get(head) or {},
                }
            )

        groups = [
            {
                "id": group["id"],
                "label": group["label"],
                "description": group["description"],
                "features": [
                    {
                        "name": FEATURE_NAMES[index],
                        "value": round(probe[index], 6),
                    }
                    for index in group["indices"]
                ],
            }
            for group in FEATURE_GROUPS
        ]

        last_event = next(
            (
                event
                for event in self.store.events(50)
                if event.get("type") in {"evolve", "train", "restore"}
            ),
            {},
        )
        return {
            "ok": True,
            "model_version": current.get("model_version"),
            "current": current,
            "status": self.status(),
            "brain": {
                "input_dim": brain.input_dim,
                "feature_dim": len(FEATURE_NAMES),
                "hidden": brain.hidden,
                "param_count": brain.parameter_count(),
                "sparsity": brain.sparsity(),
                "weight_norm": brain.weight_norm(),
                "heads": list(brain.head_ids),
                "architecture": current.get("architecture")
                or architecture_info(brain.head_ids),
                "active_modules": [spec.to_dict() for spec in active_modules(brain.head_ids)],
                "pending_modules": [spec.to_dict() for spec in pending_modules(brain.head_ids)],
            },
            "probe": {
                "label": "stat /proc/self/status · process · recon",
                "values": [round(value, 6) for value in probe],
                "hidden": [round(value, 6) for value in hidden],
            },
            "input_groups": groups,
            "neurons": neurons,
            "heads": heads,
            "backups": self.store.list_backups(),
            "quarantine": self.store.list_quarantine(40),
            "negative_examples": self.store.negative_examples(40),
            "events": self.store.events(80),
            "last_event": last_event,
            "last_mutations": (last_event.get("data") or {}).get("mutations") or [],
        }

    # ------------------------------------------------------------------ datasets
    def _real_signature(self) -> tuple[int, int]:
        path = self.settings.log_dir / "actions.jsonl"
        try:
            info = path.stat()
            return (int(info.st_mtime_ns), int(info.st_size))
        except OSError:
            return (0, 0)

    def _delta_signature(self) -> tuple[int, int]:
        """Count and newest mtime of persisted graph deltas."""
        delta_dir = getattr(self.settings, "delta_dir", None)
        if not delta_dir:
            return (0, 0)
        try:
            files = list(Path(delta_dir).glob("*.json"))
            newest = max((int(path.stat().st_mtime_ns) for path in files), default=0)
            return (len(files), newest)
        except OSError:
            return (0, 0)

    def _datasets(self, seed: int, limit: int | None) -> tuple[Dataset, Dataset, Dataset]:
        key = (
            seed,
            limit,
            self._real_signature() + self._delta_signature(),
            len(FEATURE_NAMES),
            tuple((spec.id, spec.version, spec.status) for spec in MODULE_SPECS),
        )
        with self._lock:
            cached = self._dataset_cache.get(key)
        if cached is None:
            cached = build_datasets(
                self.settings,
                self.sandbox,
                seed=seed,
                limit=limit,
                include_real=True,
            )
            with self._lock:
                self._dataset_cache = {key: cached}
        return cached

    # ------------------------------------------------------------------ train
    def train(
        self,
        *,
        epochs: int = 30,
        lr: float = 0.08,
        seed: int = 12012,
        limit: int | None = None,
        label: str = "Training run",
    ) -> dict[str, Any]:
        epochs = max(1, min(200, int(epochs)))
        lr = max(0.0005, min(0.5, float(lr)))
        with self._lock:
            train_set, val_set, blind_set = self._datasets(seed, limit)
            before_payload = self.store.current()
            before_brain = Brain.from_dict(before_payload)
            stem_mutations: list[dict[str, Any]] = []
            if before_brain.input_dim < len(FEATURE_NAMES):
                stem_mutations.append(
                    before_brain.extend_features(len(FEATURE_NAMES))
                )
            before = _measure(before_brain, val_set, blind_set, trained=_is_trained(before_payload))
            brain = before_brain.clone()
            started = time.time()
            training = train_network(
                brain,
                train_set,
                val_set,
                epochs=epochs,
                lr=lr,
                seed=seed,
            )
            after_val = evaluate(brain, val_set.samples)
            after_blind = evaluate(brain, blind_set.samples)
            metrics = _package_metrics(after_val, after_blind, trained=True)
            payload = self.store.save_current(
                brain,
                metrics,
                kind="training",
                label=f"{label} · {epochs} epochs",
                parent_id=before_payload.get("id"),
                training={
                    **training,
                    "epochs": epochs,
                    "lr": lr,
                    "seed": seed,
                    "elapsed_s": round(time.time() - started, 3),
                    "dataset": train_set.stats,
                    "blind_dataset": blind_set.stats,
                },
                mutations=stem_mutations,
                provenance={
                    "source": "sandbox curriculum + real observations",
                    "seed": seed,
                    "stem": architecture_info(brain.head_ids),
                },
            )
            after = payload.get("metrics") or metrics
            self.store.log_event(
                "train",
                f"trained {brain.hidden} neurons · efficiency {before.get('efficiency', 0.0)} → {after.get('efficiency', 0.0)}",
                {
                    "backup_id": payload.get("id"),
                    "before": _compact(before),
                    "after": _compact(after),
                    "epochs": epochs,
                    "history_tail": training.get("history", [])[-4:],
                },
            )
            return {
                "ok": True,
                "backup": _summary(payload),
                "before": before,
                "after": after,
                "metrics": metrics,
                "training": training,
                "dataset": train_set.stats,
                "elapsed_s": round(time.time() - started, 3),
            }

    # ------------------------------------------------------------------ evolve
    def evolve(
        self,
        *,
        generations: int = 3,
        population: int = 4,
        structural: bool = True,
        architecture: bool = False,
        epochs_per_candidate: int = 6,
        seed: int = 12012,
        limit: int | None = None,
        llm_model: str | None = None,
        llm_client: Any | None = None,
    ) -> dict[str, Any]:
        generations = max(1, min(12, int(generations)))
        population = max(1, min(8, int(population)))
        epochs_per_candidate = max(1, min(30, int(epochs_per_candidate)))
        model_name = llm_model or self.settings.ollama_model
        if llm_client is None and architecture and self.settings.enable_llm_audit:
            llm_client = llm_audit.OllamaClient(
                self.settings.ollama_url, timeout=self.settings.llm_audit_timeout
            )
        with self._lock:
            train_set, val_set, blind_set = self._datasets(seed, limit)
            start_payload = self.store.current()
            current_brain = Brain.from_dict(start_payload)
            stem_mutations: list[dict[str, Any]] = []
            if current_brain.input_dim < len(FEATURE_NAMES):
                stem_mutations.append(
                    current_brain.extend_features(len(FEATURE_NAMES))
                )
            current_metrics = _measure(
                current_brain, val_set, blind_set, trained=_is_trained(start_payload)
            )
            current_id = start_payload.get("id")
            chain: list[dict[str, Any]] = []
            accepted = 0
            rejected = 0
            self.store.log_event(
                "evolve_start",
                f"evolution start · {generations} generations · population {population}"
                + (" · architecture" if architecture else ""),
                {
                    "generations": generations,
                    "population": population,
                    "structural": structural,
                    "architecture": architecture,
                    "llm_model": model_name if architecture else None,
                    "epochs_per_candidate": epochs_per_candidate,
                    "start_id": current_id,
                },
            )

            for generation in range(1, generations + 1):
                candidates: list[dict[str, Any]] = []
                candidates.append(
                    self._candidate(
                        "control",
                        current_brain,
                        train_set,
                        val_set,
                        seed=seed + generation * 101 + 1,
                        epochs=epochs_per_candidate,
                        mutations=[],
                    )
                )
                if population >= 2:
                    candidates.append(
                        self._candidate(
                            "weights",
                            current_brain,
                            train_set,
                            val_set,
                            seed=seed + generation * 101 + 2,
                            epochs=epochs_per_candidate,
                            mutation={
                                "kind": "weights",
                                "rate": 0.15,
                                "sigma": 0.08,
                            },
                        )
                    )
                if population >= 3:
                    candidates.append(
                        self._candidate(
                            "weights_strong",
                            current_brain,
                            train_set,
                            val_set,
                            seed=seed + generation * 101 + 3,
                            epochs=epochs_per_candidate,
                            mutation={
                                "kind": "weights",
                                "rate": 0.35,
                                "sigma": 0.14,
                            },
                        )
                    )
                if structural and population >= 4:
                    candidates.append(
                        self._candidate(
                            "add_neuron" if generation % 2 else "prune_neuron",
                            current_brain,
                            train_set,
                            val_set,
                            seed=seed + generation * 101 + 4,
                            epochs=epochs_per_candidate,
                            mutation={
                                "kind": "add_neuron" if generation % 2 else "prune_neuron"
                            },
                        )
                    )
                if structural and population >= 5:
                    candidates.append(
                        self._candidate(
                            "prune_connections",
                            current_brain,
                            train_set,
                            val_set,
                            seed=seed + generation * 101 + 5,
                            epochs=epochs_per_candidate,
                            mutation={"kind": "prune_connections", "rate": 0.06},
                        )
                    )
                if architecture:
                    for offset, spec in enumerate(pending_modules(current_brain.head_ids)):
                        candidates.append(
                            self._candidate(
                                f"add_head:{spec.id}",
                                current_brain,
                                train_set,
                                val_set,
                                seed=seed + generation * 101 + 20 + offset,
                                epochs=epochs_per_candidate,
                                mutation={"kind": "add_head", "module": spec.id},
                            )
                        )

                valid = [item for item in candidates if item["brain"] is not None]
                if not valid:
                    break
                for item in valid:
                    item_brain = item["brain"]
                    blind_metrics = evaluate(item_brain, blind_set.samples)
                    candidate_metrics = _package_metrics(
                        item["val_metrics"], blind_metrics, trained=True
                    )
                    candidate_metrics["params"] = item_brain.parameter_count()
                    candidate_metrics["hidden"] = item_brain.hidden
                    item["blind_metrics"] = blind_metrics
                    item["candidate_metrics"] = candidate_metrics
                    item["blind_accuracy"] = candidate_metrics["blind_accuracy"]
                    item["efficiency"] = candidate_metrics["efficiency"]
                valid.sort(key=lambda item: item["efficiency"], reverse=True)

                current_eff = current_metrics.get("efficiency", 0.0)
                current_params = current_payload_params(current_metrics)
                chosen: dict[str, Any] | None = None
                audits: list[dict[str, Any]] = []
                # Architecture candidates are considered first: a new head is a
                # capability expansion, so it may win with a small efficiency
                # tolerance, but only after the LLM usefulness audit.
                ordered = sorted(
                    valid,
                    key=lambda item: (0 if item.get("module") else 1, -item["efficiency"]),
                )
                for item in ordered:
                    candidate_eff = item["efficiency"]
                    candidate_params = item["brain"].parameter_count()
                    improved = candidate_eff > current_eff + 0.001
                    compact = (
                        candidate_eff >= current_eff - 0.001
                        and candidate_params < current_params
                        and "prune" in item["name"]
                    )
                    capability = bool(item.get("module")) and (
                        candidate_eff >= current_eff - 0.02
                    )
                    item["improved"] = improved
                    item["compact"] = compact
                    item["capability"] = capability
                    if not (improved or compact or capability):
                        continue
                    module_id = item.get("module")
                    if module_id:
                        spec = next(
                            (row for row in MODULE_SPECS if row.id == module_id),
                            None,
                        )
                        if spec is None:
                            continue
                        audit = llm_audit.audit_module(
                            spec,
                            list(train_set.samples) + list(val_set.samples),
                            model=model_name,
                            client=llm_client,
                            extra_evidence=self._audit_context(
                                current_brain,
                                item,
                                train_set,
                                val_set,
                                blind_set,
                            ),
                            known_heads=current_brain.head_ids,
                            known_modules=[row.id for row in MODULE_SPECS],
                        )
                        audits.append(
                            {
                                "module": spec.id,
                                "candidate": item["name"],
                                **audit,
                            }
                        )
                        item["llm_audit"] = audit
                        understanding = str(audit.get("understanding") or "")
                        self.store.log_event(
                            "llm_audit",
                            f"LLM audit {spec.id} (advisory): "
                            + ("useful" if audit.get("useful") else "not useful")
                            + (
                                f" · {understanding[:110]}"
                                if understanding
                                else f" ({audit.get('reason', '')[:120]})"
                            ),
                            audit,
                        )
                        # Advisory only: the semantic verdict is recorded, but
                        # the deterministic efficiency/parameter gates above
                        # decide whether the candidate is accepted.
                    chosen = item
                    break

                winner_name = chosen["name"] if chosen else (
                    valid[0]["name"] + " (none accepted)"
                )
                decision = "accepted" if chosen else "rejected"
                winner_eff = chosen["efficiency"] if chosen else valid[0]["efficiency"]
                chosen_brain = chosen["brain"] if chosen else None
                winner_params = (
                    chosen_brain.parameter_count()
                    if chosen_brain is not None
                    else valid[0]["brain"].parameter_count()
                )
                for item in valid:
                    item.pop("brain", None)
                chain.append(
                    {
                        "generation": generation,
                        "decision": decision,
                        "winner": winner_name,
                        "candidate_efficiency": winner_eff,
                        "current_efficiency": current_eff,
                        "candidate_params": winner_params,
                        "current_params": current_params,
                        "llm_audits": [
                            {
                                "module": row["module"],
                                "candidate": row["candidate"],
                                "available": row.get("available"),
                                "useful": row.get("useful"),
                                "score": row.get("score"),
                                "confidence": row.get("confidence"),
                                "reason": row.get("reason"),
                                "understanding": row.get("understanding"),
                                "distinct_from": row.get("distinct_from"),
                                "checks": row.get("checks"),
                                "rejected_by": row.get("rejected_by"),
                            }
                            for row in audits
                        ],
                        "candidates": [
                            {
                                "name": item["name"],
                                "efficiency": item["efficiency"],
                                "val_accuracy": item["val_accuracy"],
                                "blind_accuracy": item["blind_accuracy"],
                                "val_loss": item["val_loss"],
                                "params": item["params"],
                                "hidden": item["hidden"],
                                "module": item.get("module"),
                                "improved": item.get("improved"),
                                "compact": item.get("compact"),
                                "llm_useful": (item.get("llm_audit") or {}).get("useful"),
                                "mutations": item["mutations"],
                            }
                            for item in valid
                        ],
                    }
                )
                self.store.log_event(
                    "evolve",
                    f"generation {generation}: {decision} {winner_name} "
                    f"({current_eff:.3f} → {winner_eff:.3f})",
                    {
                        "generation": generation,
                        "decision": decision,
                        "winner": winner_name,
                        "mutations": chosen["mutations"] if chosen else [],
                        "candidate": chosen,
                        "current_efficiency": current_eff,
                        "candidate_efficiency": winner_eff,
                        "llm_audits": [
                            {
                                "module": row["module"],
                                "useful": row.get("useful"),
                                "score": row.get("score"),
                                "understanding": row.get("understanding"),
                                "reason": row.get("reason"),
                            }
                            for row in audits
                        ],
                    },
                )
                if chosen and chosen_brain is not None:
                    mutations = list(chosen["mutations"])
                    if stem_mutations:
                        mutations = stem_mutations + mutations
                        stem_mutations = []
                    payload = self.store.save_current(
                        chosen_brain,
                        chosen["candidate_metrics"],
                        kind="evolution",
                        label=f"Evolution g{generation} · {chosen['name']}",
                        parent_id=current_id,
                        training=chosen.get("training") or {},
                        mutations=mutations,
                        provenance={
                            "source": "population evolution + architecture audit",
                            "generation": generation,
                            "winner": chosen["name"],
                            "module": chosen.get("module"),
                            "llm_audit": chosen.get("llm_audit"),
                            "seed": seed,
                        },
                    )
                    current_id = payload.get("id")
                    current_brain = chosen_brain
                    current_metrics = chosen["candidate_metrics"]
                    accepted += 1
                else:
                    rejected += 1

            self.store.log_event(
                "evolve_done",
                f"evolution finished · {accepted} accepted / {rejected} rejected",
                {"accepted": accepted, "rejected": rejected, "final_id": current_id},
            )
            return {
                "ok": True,
                "accepted": accepted,
                "rejected": rejected,
                "chain": chain,
                "final_id": current_id,
                "final_metrics": current_metrics,
                "architecture": architecture_info(current_brain.head_ids),
                "backup": _summary(self.store.current()),
            }

    def _audit_context(
        self,
        current_brain: Brain,
        item: dict[str, Any],
        train_set: Dataset,
        val_set: Dataset,
        blind_set: Dataset,
    ) -> dict[str, Any]:
        """Concrete architecture context for a semantic module audit.

        The LLM must reason about the real head set, the real candidate metrics
        and the immovable invariants, not about a made-up agent.
        """
        try:
            versions = self.store.list_versions(8)
        except Exception:  # the version chain is optional evidence
            versions = []
        return {
            "architecture": architecture_info(current_brain.head_ids),
            "existing_heads": [
                {
                    "head_id": head,
                    "label": HEAD_LABELS.get(head, head),
                    "kind": HEAD_KIND.get(head, "unknown"),
                }
                for head in current_brain.head_ids
            ],
            "module_registry": [spec.to_dict() for spec in MODULE_SPECS],
            "candidate": {
                "name": item.get("name"),
                "module": item.get("module"),
                "efficiency": item.get("efficiency"),
                "val_accuracy": item.get("val_accuracy"),
                "blind_accuracy": item.get("blind_accuracy"),
                "params": item.get("params"),
                "hidden": item.get("hidden"),
                "mutations": item.get("mutations") or [],
            },
            "dataset": {
                "train": len(train_set.samples),
                "validation": len(val_set.samples),
                "blind": len(blind_set.samples),
                "blind_seed_separated": True,
                "blind_excludes_real_samples": True,
            },
            "version_chain": [
                {
                    "version": row.get("version"),
                    "score": row.get("score"),
                    "significant": row.get("significant"),
                    "summary": row.get("summary"),
                }
                for row in versions
            ],
            "invariants": [
                "a module adds one static expert/oracle and one neural head",
                "evolved modules are declarative, audited and never executed as generated code",
                "neural output never overrides the sandbox policy",
                "base feature indices 0..51 are immutable",
                "LLM audit is advisory; deterministic gates decide acceptance",
                "no instinct, reflection or bridge layer is involved",
            ],
        }

    def _candidate(
        self,
        name: str,
        current_brain: Brain,
        train_set: Dataset,
        val_set: Dataset,
        *,
        seed: int,
        epochs: int,
        mutations: list[dict[str, Any]] | None = None,
        mutation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        brain = current_brain.clone()
        applied: list[dict[str, Any]] = list(mutations or [])
        module_id: str | None = None
        if brain.input_dim < len(FEATURE_NAMES):
            applied.append(brain.extend_features(len(FEATURE_NAMES)))
        if mutation:
            rng = random.Random(seed)
            kind = mutation.get("kind")
            if kind == "add_head":
                module_id = str(mutation.get("module") or "")
                spec = next((row for row in MODULE_SPECS if row.id == module_id), None)
                if spec is None:
                    return {
                        "name": name,
                        "brain": None,
                        "mutations": applied,
                        "training": {},
                        "val_metrics": {},
                        "val_accuracy": 0.0,
                        "val_loss": 1.0,
                        "params": brain.parameter_count(),
                        "hidden": brain.hidden,
                        "module": module_id,
                    }
                result = brain.add_head(spec, rng)
                if result:
                    applied.append(result)
            elif kind == "weights":
                applied.append(
                    brain.mutate_weights(
                        rng,
                        rate=float(mutation.get("rate", 0.15)),
                        sigma=float(mutation.get("sigma", 0.08)),
                    )
                )
            elif kind == "add_neuron":
                result = brain.add_neuron(rng)
                if result:
                    applied.append(result)
            elif kind == "prune_neuron":
                result = brain.prune_neuron(rng)
                if result:
                    applied.append(result)
            elif kind == "prune_connections":
                applied.append(
                    brain.prune_connections(rng, rate=float(mutation.get("rate", 0.06)))
                )
        training = train_network(
            brain,
            train_set,
            val_set,
            epochs=epochs,
            lr=0.08,
            seed=seed,
        )
        val_metrics = evaluate(brain, val_set.samples)
        return {
            "name": name,
            "brain": brain,
            "mutations": applied,
            "training": training,
            "val_metrics": val_metrics,
            "val_accuracy": val_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "params": brain.parameter_count(),
            "hidden": brain.hidden,
            "module": module_id,
        }

    # ------------------------------------------------------------------ audit
    def audit(
        self,
        *,
        seed: int = 12012,
        limit: int | None = None,
        quarantine_on_fail: bool = False,
        restore_to: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            _, val_set, blind_set = self._datasets(seed, limit)
            current_payload = self.store.current()
            golden_payload = self.store.golden()
            current_brain = Brain.from_dict(current_payload)
            golden_brain = Brain.from_dict(golden_payload) if golden_payload else current_brain
            current = _measure(
                current_brain, val_set, blind_set, trained=_is_trained(current_payload)
            )
            golden = _measure(
                golden_brain, val_set, blind_set, trained=_is_trained(golden_payload)
            )
            criteria = {
                "blind_not_below_golden": current["blind_accuracy"]
                >= golden["blind_accuracy"] - 0.03,
                "applicability": current["applicability_accuracy"] >= 0.7,
                "calibration": current["calibration_error"] <= 0.3,
                "not_below_random": current["efficiency"] >= 0.45,
            }
            verdict = "pass" if all(criteria.values()) else "fail"
            if golden_payload:
                self.store.update_metrics(GOLDEN_ID, {**golden, "trained": False})
            if current_payload.get("id") != GOLDEN_ID:
                self.store.update_metrics(current_payload.get("id", ""), current)
            self.store.log_event(
                "audit",
                f"blind audit {verdict.upper()} · efficiency {current['efficiency']} vs golden {golden['efficiency']}",
                {
                    "verdict": verdict,
                    "criteria": criteria,
                    "current": _compact(current),
                    "golden": _compact(golden),
                },
            )
            result = {
                "ok": True,
                "verdict": verdict,
                "criteria": criteria,
                "current": current,
                "golden": golden,
                "blind_samples": len(blind_set.samples),
                "quarantine": None,
            }
            if verdict == "fail" and quarantine_on_fail:
                if current_payload.get("id") == GOLDEN_ID:
                    result["quarantine"] = {
                        "skipped": "current line is the Golden Base",
                    }
                else:
                    result["quarantine"] = self._quarantine_from_audit(
                        result,
                        restore_to=restore_to,
                        current=self.store.current(),
                    )
            return result

    def audit_module(
        self,
        module_id: str,
        *,
        model: str | None = None,
        client: Any | None = None,
        seed: int = 12012,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Run the semantic usefulness audit for one predefined module.

        This is an advisory report over real dataset evidence and the current
        architecture. It never mutates the brain, the policy or the head set.
        """
        spec = next((row for row in MODULE_SPECS if row.id == module_id), None)
        if spec is None:
            raise ValueError(f"unknown module: {module_id}")
        model_name = model or self.settings.ollama_model
        if client is None and self.settings.enable_llm_audit:
            client = llm_audit.OllamaClient(
                self.settings.ollama_url, timeout=self.settings.llm_audit_timeout
            )
        with self._lock:
            train_set, val_set, blind_set = self._datasets(seed, limit)
            current_payload = self.store.current()
            current_brain = Brain.from_dict(current_payload)
            current_metrics = _measure(
                current_brain,
                val_set,
                blind_set,
                trained=_is_trained(current_payload),
            )
            pending = spec.head_id not in current_brain.head_ids
            item = {
                "name": f"add_head:{spec.id}",
                "module": spec.id,
                "efficiency": current_metrics.get("efficiency"),
                "val_accuracy": current_metrics.get("accuracy"),
                "blind_accuracy": current_metrics.get("blind_accuracy"),
                "params": current_brain.parameter_count(),
                "hidden": current_brain.hidden,
                "mutations": (
                    [{"type": "add_head", "module": spec.id}] if pending else []
                ),
            }
            audit = llm_audit.audit_module(
                spec,
                list(train_set.samples) + list(val_set.samples),
                model=model_name,
                client=client,
                extra_evidence=self._audit_context(
                    current_brain,
                    item,
                    train_set,
                    val_set,
                    blind_set,
                ),
                known_heads=current_brain.head_ids,
                known_modules=[row.id for row in MODULE_SPECS],
            )
            self.store.log_event(
                "llm_audit",
                f"standalone LLM audit {spec.id}: "
                + ("useful" if audit.get("useful") else "not useful"),
                {"module": spec.id, "audit": audit},
            )
            return {
                "ok": True,
                "module": spec.to_dict(),
                "pending": pending,
                "audit": audit,
                "architecture": architecture_info(current_brain.head_ids),
                "current_id": current_payload.get("id"),
            }

    # -------------------------------------------------------------- foundry
    def evolution_status(self) -> dict[str, Any]:
        """Read-only view of the module and primitive foundries."""
        current = self.store.current()
        brain = Brain.from_dict(current)
        return {
            "ok": True,
            "architecture": architecture_info(brain.head_ids),
            "modules": module_foundry.status(self.settings),
            "primitives": primitive_foundry.primitive_foundry_status(self.settings),
            "current_id": current.get("id"),
        }

    def propose_module(self, candidate_id: str) -> dict[str, Any]:
        spec = module_foundry.propose(candidate_id)
        validation = module_foundry.validate_module(spec)
        result: dict[str, Any] = {
            "ok": validation["ok"],
            "module": spec.to_dict(),
            "validation": validation,
            "source": module_foundry.materialize_source(spec),
        }
        if validation["ok"]:
            result["probe"] = module_foundry.probe(spec)
        return result

    def evolve_modules(
        self,
        *,
        candidates: list[str] | None = None,
        promote_all: bool = False,
        model: str | None = None,
        client: Any | None = None,
        seed: int = 12012,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Run the deterministic module foundry and promote valid modules.

        The semantic LLM audit is recorded as advisory evidence only. Promotion
        requires the deterministic gates (id shape, base collision, template,
        bounded params, label rule, auditable source) and a static probe.
        Promoting a module registers its static expert/oracle and makes its
        neural head available to the next architecture evolution; it does not
        train or mutate the current brain.
        """
        ids = list(candidates or [])
        if promote_all:
            ids = [row["id"] for row in module_foundry.candidates()]
        if not ids:
            raise ValueError("no module candidates selected")
        model_name = model or self.settings.ollama_model
        if client is None and self.settings.enable_llm_audit:
            client = llm_audit.OllamaClient(
                self.settings.ollama_url, timeout=self.settings.llm_audit_timeout
            )
        with self._lock:
            current_payload = self.store.current()
            current_brain = Brain.from_dict(current_payload)
            # The semantic audit is advisory. When no LLM client is configured
            # the deterministic gates alone decide, so the real dataset is not
            # built just to fill an audit record that is marked unavailable.
            samples: list[Any] = []
            audit_sets: tuple[Dataset, Dataset, Dataset] | None = None
            if client is not None:
                train_set, val_set, blind_set = self._datasets(seed, limit)
                samples = list(train_set.samples) + list(val_set.samples)
                audit_sets = (train_set, val_set, blind_set)
            results: list[dict[str, Any]] = []
            for candidate_id in ids:
                spec = module_foundry.propose(candidate_id)
                validation = module_foundry.validate_module(spec)
                entry: dict[str, Any] = {
                    "candidate": candidate_id,
                    "module": spec.to_dict(),
                    "validation": validation,
                    "promoted": False,
                    "audit": None,
                }
                if not validation["ok"]:
                    entry["reason"] = "deterministic validation failed"
                    results.append(entry)
                    continue
                item = {
                    "name": f"add_head:{spec.id}",
                    "module": spec.id,
                    "efficiency": None,
                    "val_accuracy": None,
                    "blind_accuracy": None,
                    "params": current_brain.parameter_count(),
                    "hidden": current_brain.hidden,
                    "mutations": [{"type": "add_head", "module": spec.id}],
                }
                audit = llm_audit.audit_module(
                    spec,
                    samples,
                    model=model_name,
                    client=client,
                    extra_evidence=(
                        self._audit_context(
                            current_brain, item, *audit_sets
                        )
                        if audit_sets is not None
                        else None
                    ),
                    known_heads=current_brain.head_ids,
                    known_modules=[row.id for row in MODULE_SPECS],
                )
                entry["audit"] = audit
                promoted = module_foundry.promote(
                    self.settings,
                    spec,
                    audit=audit,
                    provenance={
                        "source": "deterministic module foundry",
                        "candidate": candidate_id,
                        "current_id": current_payload.get("id"),
                    },
                )
                entry.update(
                    {
                        "promoted": True,
                        "validation": promoted["validation"],
                        "probe": promoted["probe"],
                        "record": promoted["record"],
                    }
                )
                results.append(entry)
                self.store.log_event(
                    "module_promote",
                    f"evolved module {spec.id} · "
                    + ("audit useful" if audit.get("useful") else "audit advisory"),
                    {
                        "module": spec.id,
                        "candidate": candidate_id,
                        "validation": promoted["validation"],
                        "probe": promoted["probe"],
                        "audit": audit,
                    },
                )
            promoted_ids = [row["module"]["id"] for row in results if row["promoted"]]
            return {
                "ok": True,
                "candidates": ids,
                "promoted": promoted_ids,
                "results": results,
                "architecture": architecture_info(current_brain.head_ids),
                "registered": [spec.to_dict() for spec in module_foundry.evolved_module_specs()],
                "current_id": current_payload.get("id"),
            }

    def propose_primitive(self, candidate_id: str) -> dict[str, Any]:
        spec = primitive_foundry.propose_primitive(candidate_id)
        validation = primitive_foundry.validate_primitive_report(spec)
        result: dict[str, Any] = {
            "ok": validation["ok"],
            "primitive": spec.to_dict(),
            "validation": validation,
            "source": primitive_foundry.materialize_source(spec),
        }
        if validation["ok"]:
            try:
                result["probe"] = primitive_foundry.probe_primitive(self.sandbox, spec)
            except Exception as exc:  # probe is diagnostic, not promotion
                result["probe"] = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        return result

    def evolve_primitives(
        self,
        *,
        candidates: list[str] | None = None,
        promote_all: bool = False,
    ) -> dict[str, Any]:
        """Validate, sandbox-probe and promote deterministic read-only primitives.

        Promotion appends one ``action:<name>`` feature to the versioned stem.
        Existing feature indices never move and the neural brain is not trained
        or mutated here; the next training/evolution extends the stem.
        """
        ids = list(candidates or [])
        if promote_all:
            ids = [row["action"] for row in primitive_foundry.primitive_candidates()]
        if not ids:
            raise ValueError("no primitive candidates selected")
        with self._lock:
            results: list[dict[str, Any]] = []
            for candidate_id in ids:
                spec = primitive_foundry.propose_primitive(candidate_id)
                validation = primitive_foundry.validate_primitive_report(spec)
                entry: dict[str, Any] = {
                    "candidate": candidate_id,
                    "primitive": spec.to_dict(),
                    "validation": validation,
                    "promoted": False,
                }
                if not validation["ok"]:
                    entry["reason"] = "deterministic validation failed"
                    results.append(entry)
                    continue
                try:
                    promoted = primitive_foundry.promote_primitive(
                        self.settings,
                        spec,
                        sandbox=self.sandbox,
                        audit={"deterministic": validation},
                        provenance={"source": "deterministic primitive foundry"},
                    )
                except ValueError as exc:
                    entry["reason"] = str(exc)
                    results.append(entry)
                    continue
                entry.update(
                    {
                        "promoted": True,
                        "probe": promoted["probe"],
                        "record": promoted["record"],
                    }
                )
                results.append(entry)
                self.store.log_event(
                    "primitive_promote",
                    f"evolved primitive {spec.action} · sandbox probe passed",
                    {
                        "primitive": spec.action,
                        "template": spec.template,
                        "probe": promoted["probe"],
                    },
                )
            promoted_ids = [
                row["primitive"]["action"] for row in results if row["promoted"]
            ]
            return {
                "ok": True,
                "candidates": ids,
                "promoted": promoted_ids,
                "results": results,
                "available_actions": primitive_foundry.available_actions(),
                "feature_dim": len(FEATURE_NAMES),
                "registered": primitive_foundry.evolved_primitives(),
            }

    # ------------------------------------------------------------------ backups
    def create_backup(self, label: str = "Manual backup") -> dict[str, Any]:
        with self._lock:
            payload = self.store.create_manual(
                label or "Manual backup",
                metrics=self.store.current().get("metrics"),
            )
            self.store.log_event(
                "backup",
                f"manual backup {payload.get('id')}",
                {"backup_id": payload.get("id")},
            )
            return {"ok": True, "backup": _summary(payload)}

    def restore(self, backup_id: str) -> dict[str, Any]:
        with self._lock:
            payload = self.store.restore(backup_id)
            return {"ok": True, "backup": _summary(payload)}

    # --------------------------------------------------------------- quarantine
    def quarantine(
        self,
        backup_id: str | None = None,
        *,
        reason: str = "",
        category: str = "manual",
        source: str = "manual",
        restore_to: str | None = None,
        bisection: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if category not in QUARANTINE_CATEGORIES:
            raise ValueError(f"unknown quarantine category: {category}")
        with self._lock:
            record = self.store.quarantine_backup(
                backup_id,
                reason=reason,
                category=category,
                source=source,
                restore_to=restore_to,
                bisection=bisection,
            )
            return {
                "ok": True,
                "quarantine": quarantine_summary(record),
                "current_id": self.store.current().get("id"),
                "rolled_back": bool(record.get("restored_to")),
            }

    def list_quarantine(self, limit: int = 40) -> dict[str, Any]:
        return {
            "ok": True,
            "quarantine": self.store.list_quarantine(limit),
            "negative_examples": self.store.negative_examples(limit),
        }

    def immune_status(self) -> dict[str, Any]:
        """Read-only dashboard for the three audit tiers and quarantine."""
        events = self.store.events(160)
        last_audit = next(
            (event for event in events if event.get("type") == "audit"), {}
        )
        last_llm = next(
            (
                event
                for event in events
                if event.get("type") == "llm_audit"
            ),
            {},
        )
        last_quarantine = next(
            (event for event in events if event.get("type") == "quarantine"), {}
        )
        quarantine = self.store.list_quarantine(40)
        return {
            "ok": True,
            "stable_point": GOLDEN_ID,
            "tiers": {
                "oracle": {
                    "status": "deterministic",
                    "mode": "static expert/oracle consilium",
                    "advisory": True,
                    "last_verdict": None,
                },
                "blind": {
                    "status": (last_audit.get("data") or {}).get("verdict", "unknown"),
                    "mode": "seed-separated blind holdout",
                    "advisory": False,
                    "last_at": last_audit.get("ts"),
                    "criteria": (last_audit.get("data") or {}).get("criteria") or {},
                    "current": (last_audit.get("data") or {}).get("current") or {},
                    "golden": (last_audit.get("data") or {}).get("golden") or {},
                },
                "llm": {
                    "status": _llm_status(last_llm),
                    "mode": "read-only semantic audit",
                    "advisory": True,
                    "last_at": last_llm.get("ts"),
                    "message": last_llm.get("message"),
                },
            },
            "quarantine": {
                "count": len(quarantine),
                "active": sum(
                    1 for row in quarantine if row.get("status") != "archived"
                ),
                "last_at": last_quarantine.get("ts"),
                "latest": quarantine[0] if quarantine else None,
                "negative_examples": self.store.negative_examples(40),
            },
        }

    def immune(
        self,
        *,
        seed: int = 12012,
        limit: int | None = None,
        restore_to: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Deterministic immune check: blind audit → quarantine → rollback.

        The LLM is never consulted here. A failed blind protocol forks the bad
        line into quarantine and moves the current pointer to a stable backup.
        """
        with self._lock:
            audit = self.audit(seed=seed, limit=limit)
            current = self.store.current()
            current_id = current.get("id")
            if audit["verdict"] == "pass":
                return {
                    "ok": True,
                    "verdict": "pass",
                    "action": "none",
                    "reason": "blind protocol passed",
                    "current_id": current_id,
                    "audit": audit,
                    "quarantine": None,
                }
            bisection = self._immune_bisection(audit)
            category = _quarantine_category(audit, bisection)
            if current_id == GOLDEN_ID:
                return {
                    "ok": True,
                    "verdict": "fail",
                    "action": "none",
                    "reason": "current line is the Golden Base; nothing to roll back to",
                    "category": category,
                    "current_id": current_id,
                    "audit": audit,
                    "quarantine": None,
                }
            target = self._stable_target(restore_to, bisection, exclude=current_id)
            if dry_run:
                return {
                    "ok": True,
                    "verdict": "fail",
                    "action": "would_quarantine",
                    "reason": "dry run; no files were changed",
                    "category": category,
                    "restore_to": target,
                    "bisection": bisection,
                    "current_id": current_id,
                    "audit": audit,
                    "quarantine": None,
                }
            record = self._quarantine_from_audit(
                audit,
                restore_to=restore_to,
                current=current,
                bisection=bisection,
            )
            return {
                "ok": True,
                "verdict": "fail",
                "action": "quarantined_and_rolled_back",
                "category": category,
                "restore_to": record.get("restored_to"),
                "bisection": bisection,
                "current_id": self.store.current().get("id"),
                "audit": audit,
                "quarantine": record,
            }

    def _immune_bisection(self, audit: dict[str, Any]) -> dict[str, Any] | None:
        """Locate the first bad backup for the failed blind criterion."""
        criteria = audit.get("criteria") or {}
        golden = audit.get("golden") or {}
        if not criteria.get("blind_not_below_golden", True):
            metric = "blind_accuracy"
            direction = "below"
            threshold = float(golden.get("blind_accuracy", 0.0)) - 0.03
        elif not criteria.get("applicability", True):
            metric, direction, threshold = "accuracy", "below", 0.7
        elif not criteria.get("calibration", True):
            metric, direction, threshold = "calibration_error", "above", 0.3
        elif not criteria.get("not_below_random", True):
            metric, direction, threshold = "efficiency", "below", 0.45
        else:
            return None
        try:
            return bisect_brain(
                self.store,
                metric=metric,
                direction=direction,
                threshold=threshold,
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _stable_target(
        self,
        restore_to: str | None,
        bisection: dict[str, Any] | None,
        *,
        exclude: str | None = None,
    ) -> str:
        """Pick the rollback point: explicit backup, last good line, or golden."""
        if restore_to:
            return restore_to
        if bisection:
            last_false = bisection.get("last_false") or {}
            candidate = last_false.get("id")
            if (
                candidate
                and candidate != GOLDEN_ID
                and candidate != exclude
                and last_false.get("value") is not None
            ):
                quarantined = {
                    str(row.get("backup_id"))
                    for row in self.store.quarantine_entries(400)
                    if row.get("status") != "archived"
                }
                if candidate not in quarantined:
                    try:
                        self.store.get_backup(str(candidate))
                    except (OSError, ValueError):
                        pass
                    else:
                        return str(candidate)
        return GOLDEN_ID

    def _quarantine_from_audit(
        self,
        audit: dict[str, Any],
        *,
        restore_to: str | None,
        current: dict[str, Any] | None = None,
        bisection: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = current or self.store.current()
        if bisection is None:
            bisection = self._immune_bisection(audit)
        category = _quarantine_category(audit, bisection)
        target = self._stable_target(
            restore_to, bisection, exclude=payload.get("id")
        )
        failed = [
            name
            for name, passed in (audit.get("criteria") or {}).items()
            if not passed
        ]
        reason = "blind protocol failed: " + (", ".join(failed) or "unknown criterion")
        record = self.store.quarantine_backup(
            payload.get("id"),
            reason=reason,
            category=category,
            source="blind protocol",
            restore_to=target,
            bisection=bisection,
        )
        summary = quarantine_summary(record)
        self.store.log_event(
            "immune",
            f"quarantined {payload.get('id')} · {category}"
            + (f" · rolled back to {target}" if target else ""),
            {
                "quarantine_id": summary.get("id"),
                "backup_id": payload.get("id"),
                "category": category,
                "criteria": audit.get("criteria") or {},
                "restored_to": target,
                "bisection": {
                    "metric": (bisection or {}).get("metric"),
                    "first_true": (bisection or {}).get("first_true"),
                    "last_false": (bisection or {}).get("last_false"),
                    "method": (bisection or {}).get("method"),
                }
                if bisection
                else None,
            },
        )
        return summary

    # ------------------------------------------------------------------ inference
    def predict_hypothesis(self, hypothesis: Any, context: Any) -> dict[str, Any]:
        action = hypothesis.action.action
        target = hypothesis.action.target
        modifier = hypothesis.action.modifier or {}
        features = extract_features(
            action,
            target,
            modifier,
            settings=self.settings,
            target_kind=getattr(hypothesis, "target_kind", None),
            goal=getattr(context, "goal", "recon"),
        )
        payload = self.store.current()
        brain = Brain.from_dict(payload)
        hidden, outputs = brain.forward(features)
        expert_head = f"expert_{getattr(hypothesis, 'expert_id', '')}"
        expert_value = outputs.get(expert_head)
        oracle_values = {
            head: round(outputs[head], 6)
            for head in brain.head_ids
            if head.startswith("oracle_")
        }
        support = (
            sum(oracle_values.values()) / len(oracle_values) if oracle_values else 0.0
        )
        return {
            "enabled": _is_trained(payload),
            "expert_head": expert_head if expert_value is not None else None,
            "expert_value": round(expert_value, 6) if expert_value is not None else None,
            "support": round(support, 6),
            "oracles": oracle_values,
            "hidden": [round(value, 6) for value in hidden],
            "features": len(features),
        }


def _llm_status(event: dict[str, Any]) -> str:
    if not event:
        return "unknown"
    data = event.get("data") or {}
    audit = data.get("audit") if isinstance(data.get("audit"), dict) else data
    if not audit.get("available", False):
        return "unavailable"
    return "useful" if audit.get("useful") else "not_useful"


def _quarantine_category(
    audit: dict[str, Any], bisection: dict[str, Any] | None = None
) -> str:
    """Map deterministic blind-audit failures to the protocol's causes."""
    criteria = audit.get("criteria") or {}
    if not criteria.get("calibration", True):
        return "bad_evaluator"
    if not criteria.get("blind_not_below_golden", True):
        return "bad_direction" if _bad_span(bisection) == "cluster" else "bad_mutation"
    if not criteria.get("applicability", True):
        return "bad_curriculum"
    if not criteria.get("not_below_random", True):
        return "bad_direction"
    return "anomaly"


def _bad_span(bisection: dict[str, Any] | None) -> str:
    """Distinguish a single bad mutation from a cluster/direction problem."""
    if not bisection:
        return "single"
    first = (bisection.get("first_true") or {}).get("id")
    tip = (bisection.get("range") or {}).get("to")
    if first and tip and first != tip:
        return "cluster"
    return "single"


def _measure(
    brain: Brain,
    val_set: Dataset,
    blind_set: Dataset,
    *,
    trained: bool,
) -> dict[str, Any]:
    val = evaluate(brain, val_set.samples)
    blind = evaluate(brain, blind_set.samples)
    metrics = _package_metrics(val, blind, trained=trained)
    metrics["params"] = brain.parameter_count()
    metrics["hidden"] = brain.hidden
    return metrics


def _package_metrics(
    val: dict[str, Any],
    blind: dict[str, Any],
    *,
    trained: bool,
) -> dict[str, Any]:
    val_loss = float(val.get("loss", 0.0))
    blind_loss = float(blind.get("loss", 0.0))
    efficiency = (
        0.4 * float(val.get("accuracy", 0.0))
        + 0.4 * float(blind.get("accuracy", 0.0))
        + 0.1 * (1.0 - min(1.0, val_loss))
        + 0.1 * (1.0 - min(1.0, blind_loss))
    )
    return {
        "trained": trained,
        "efficiency": round(efficiency, 4),
        "accuracy": val.get("accuracy", 0.0),
        "blind_accuracy": blind.get("accuracy", 0.0),
        "loss": val.get("loss", 0.0),
        "blind_loss": blind.get("loss", 0.0),
        "applicability_accuracy": val.get("applicability_accuracy", 0.0),
        "denied_accuracy": blind.get("denied_accuracy", 0.0),
        "calibration_error": blind.get("calibration_error", 0.0),
        "per_head": val.get("per_head", {}),
        "blind_per_head": blind.get("per_head", {}),
        "val_samples": val.get("samples", 0),
        "blind_samples": blind.get("samples", 0),
    }


def _is_trained(payload: dict[str, Any]) -> bool:
    metrics = payload.get("metrics") or {}
    return bool(metrics.get("trained") or payload.get("training") or payload.get("mutations"))


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "efficiency": metrics.get("efficiency", 0.0),
        "accuracy": metrics.get("accuracy", 0.0),
        "blind_accuracy": metrics.get("blind_accuracy", 0.0),
        "loss": metrics.get("loss", 0.0),
        "calibration_error": metrics.get("calibration_error", 0.0),
    }


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics") or {}
    topology = payload.get("topology") or {}
    return {
        "id": payload.get("id"),
        "kind": payload.get("kind"),
        "label": payload.get("label"),
        "created_at": payload.get("created_at"),
        "parent_id": payload.get("parent_id"),
        "efficiency": metrics.get("efficiency", 0.0),
        "accuracy": metrics.get("accuracy", 0.0),
        "blind_accuracy": metrics.get("blind_accuracy", 0.0),
        "loss": metrics.get("loss", 0.0),
        "hidden": topology.get("hidden", 0),
        "params": topology.get("params", 0),
        "architecture": payload.get("architecture") or {},
        "mutations": payload.get("mutations") or [],
        "trained": bool(metrics.get("trained")),
    }


def current_payload_params(metrics: dict[str, Any]) -> int:
    return int((metrics.get("params") or 0))

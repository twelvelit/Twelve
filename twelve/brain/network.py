from __future__ import annotations

import math
import random
from typing import Any

from ..architecture import (
    BASE_EXPERT_HEAD_IDS as EXPERT_HEAD_IDS,
    BASE_HEAD_IDS,
    BASE_HEAD_IDS as HEAD_IDS,
    BASE_ORACLE_HEAD_IDS as ORACLE_HEAD_IDS,
    HEAD_KIND,
    HEAD_LABELS,
    ModuleSpec,
    architecture_info,
)
from .features import FEATURE_NAMES

MODEL_VERSION = "neural-0.2"


class Brain:
    """A small, mutable multi-head network.

    The feature stem is versioned: the original 52 Golden Base indices never
    move, and later primitive features are appended with zero initial weights.
    The hidden layer is mutable and the sigmoid heads are dynamic (11 base
    heads plus any accepted architectural module heads). Weight, neuron and
    architecture evolution mutate this object; they never reinterpret an
    existing feature index.
    """

    def __init__(
        self,
        *,
        input_dim: int = len(FEATURE_NAMES),
        hidden: int = 20,
        seed: int = 12012,
        W1: list[list[float]] | None = None,
        b1: list[float] | None = None,
        W2: list[list[float]] | None = None,
        b2: list[float] | None = None,
        head_ids: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.head_ids = list(head_ids or HEAD_IDS)
        self.rng = random.Random(seed)
        if W1 is None:
            scale_in = 1.0 / math.sqrt(max(1, input_dim))
            scale_out = 1.0 / math.sqrt(max(1, hidden))
            self.W1 = [
                [self.rng.uniform(-scale_in, scale_in) for _ in range(input_dim)]
                for _ in range(hidden)
            ]
            self.b1 = [0.0 for _ in range(hidden)]
            self.W2 = [
                [self.rng.uniform(-scale_out, scale_out) for _ in range(hidden)]
                for _ in self.head_ids
            ]
            self.b2 = [0.0 for _ in self.head_ids]
        else:
            self.W1 = [list(row) for row in W1]
            self.b1 = list(b1 or [])
            self.W2 = [list(row) for row in (W2 or [])]
            self.b2 = list(b2 or [])
        self._repair_shapes()

    # ------------------------------------------------------------------ shapes
    @property
    def hidden(self) -> int:
        return len(self.W1)

    def _repair_shapes(self) -> None:
        if len(self.b1) != self.hidden:
            self.b1 = (self.b1 + [0.0] * self.hidden)[: self.hidden]
        for row in self.W1:
            if len(row) != self.input_dim:
                row[:] = (row + [0.0] * self.input_dim)[: self.input_dim]
        if len(self.W2) != len(self.head_ids):
            self.W2 = (self.W2 + [[0.0] * self.hidden for _ in self.head_ids])[
                : len(self.head_ids)
            ]
        for row in self.W2:
            if len(row) != self.hidden:
                row[:] = (row + [0.0] * self.hidden)[: self.hidden]
        if len(self.b2) != len(self.head_ids):
            self.b2 = (self.b2 + [0.0] * len(self.head_ids))[: len(self.head_ids)]

    # ------------------------------------------------------------------ forward
    def forward(self, vector: list[float]) -> tuple[list[float], dict[str, float]]:
        hidden: list[float] = []
        for index in range(self.hidden):
            total = self.b1[index]
            row = self.W1[index]
            for feature, value in zip(row, vector):
                total += feature * value
            hidden.append(math.tanh(total))
        outputs: dict[str, float] = {}
        for head_index, head_id in enumerate(self.head_ids):
            total = self.b2[head_index]
            row = self.W2[head_index]
            for neuron, value in zip(row, hidden):
                total += neuron * value
            outputs[head_id] = _sigmoid(total)
        return hidden, outputs

    def predict(self, vector: list[float]) -> dict[str, Any]:
        hidden, outputs = self.forward(vector)
        return {
            "hidden": [round(value, 6) for value in hidden],
            "heads": {head: round(value, 6) for head, value in outputs.items()},
        }

    # ------------------------------------------------------------------ cloning
    def clone(self) -> "Brain":
        return Brain(
            input_dim=self.input_dim,
            hidden=self.hidden,
            head_ids=list(self.head_ids),
            W1=[list(row) for row in self.W1],
            b1=list(self.b1),
            W2=[list(row) for row in self.W2],
            b2=list(self.b2),
        )

    # ------------------------------------------------------------------ growth
    def extend_features(self, new_dim: int, *, seed: int = 0) -> dict[str, Any]:
        """Append zero columns to the stem without reinterpreting any index.

        This is a versioned stem extension: every old feature keeps its index,
        new features start with zero weight and are learned normally. Golden
        Base is never mutated; callers extend a clone before training.
        """
        new_dim = int(new_dim)
        if new_dim <= self.input_dim:
            return {
                "type": "extend_features",
                "from": self.input_dim,
                "to": self.input_dim,
                "added": 0,
            }
        added = new_dim - self.input_dim
        for row in self.W1:
            row.extend([0.0] * added)
        old = self.input_dim
        self.input_dim = new_dim
        self._repair_shapes()
        return {
            "type": "extend_features",
            "from": old,
            "to": new_dim,
            "added": added,
        }

    def add_head(self, spec: ModuleSpec, rng: random.Random) -> dict[str, Any] | None:
        if spec.head_id in self.head_ids:
            return None
        scale = 1.0 / math.sqrt(max(1, self.hidden))
        self.head_ids.append(spec.head_id)
        self.W2.append([rng.uniform(-scale, scale) * 0.1 for _ in range(self.hidden)])
        self.b2.append(0.0)
        self._repair_shapes()
        return {
            "type": "add_head",
            "module": spec.id,
            "head": spec.head_id,
            "kind": spec.kind,
            "label": spec.label,
        }

    # ------------------------------------------------------------------ mutation
    def mutate_weights(
        self,
        rng: random.Random,
        *,
        rate: float = 0.15,
        sigma: float = 0.08,
    ) -> dict[str, Any]:
        changed = 0
        touched_neurons: set[int] = set()
        for index in range(self.hidden):
            for feature in range(self.input_dim):
                if rng.random() < rate:
                    self.W1[index][feature] += rng.gauss(0.0, sigma)
                    changed += 1
                    touched_neurons.add(index)
            if rng.random() < rate:
                self.b1[index] += rng.gauss(0.0, sigma)
                changed += 1
                touched_neurons.add(index)
        for head_index in range(len(self.head_ids)):
            for neuron in range(self.hidden):
                if rng.random() < rate:
                    self.W2[head_index][neuron] += rng.gauss(0.0, sigma)
                    changed += 1
            if rng.random() < rate:
                self.b2[head_index] += rng.gauss(0.0, sigma)
                changed += 1
        self._repair_shapes()
        return {
            "type": "weights",
            "changed": changed,
            "rate": rate,
            "sigma": sigma,
            "neurons": sorted(touched_neurons),
        }

    def add_neuron(self, rng: random.Random) -> dict[str, Any] | None:
        if self.hidden >= 48:
            return None
        source = rng.randrange(self.hidden) if self.hidden else 0
        if self.hidden:
            incoming = [
                value * 0.35 + rng.gauss(0.0, 0.02) for value in self.W1[source]
            ]
        else:
            incoming = [rng.gauss(0.0, 0.05) for _ in range(self.input_dim)]
        outgoing = [rng.gauss(0.0, 0.04) for _ in self.head_ids]
        self.W1.append(incoming)
        self.b1.append(0.0)
        for head_index in range(len(self.head_ids)):
            self.W2[head_index].append(outgoing[head_index])
        self._repair_shapes()
        return {
            "type": "add_neuron",
            "neuron": self.hidden - 1,
            "source": source if self.hidden > 1 else None,
        }

    def prune_neuron(self, rng: random.Random) -> dict[str, Any] | None:
        if self.hidden <= 6:
            return None
        contributions = []
        for neuron in range(self.hidden):
            norm = sum(abs(self.W2[head][neuron]) for head in range(len(self.head_ids)))
            contributions.append((norm, neuron))
        contributions.sort()
        _, index = contributions[0]
        frozen = [row[:] for row in self.W2]
        removed_in = self.W1.pop(index)
        self.b1.pop(index)
        for head_index in range(len(self.head_ids)):
            del self.W2[head_index][index]
        self._repair_shapes()
        return {
            "type": "prune_neuron",
            "neuron": index,
            "incoming_norm": round(sum(abs(value) for value in removed_in), 6),
            "outgoing_norm": round(
                sum(abs(frozen[head][index]) for head in range(len(self.head_ids))), 6
            ),
        }

    def prune_connections(self, rng: random.Random, *, rate: float = 0.08) -> dict[str, Any]:
        removed = 0
        for index in range(self.hidden):
            for feature in range(self.input_dim):
                if rng.random() < rate:
                    self.W1[index][feature] = 0.0
                    removed += 1
        for head_index in range(len(self.head_ids)):
            for neuron in range(self.hidden):
                if rng.random() < rate:
                    self.W2[head_index][neuron] = 0.0
                    removed += 1
        return {"type": "prune_connections", "removed": removed, "rate": rate}

    # ------------------------------------------------------------------ stats
    def parameter_count(self) -> int:
        return (
            self.hidden * self.input_dim
            + self.hidden
            + len(self.head_ids) * self.hidden
            + len(self.head_ids)
        )

    def sparsity(self) -> float:
        total = self.hidden * self.input_dim + len(self.head_ids) * self.hidden
        if not total:
            return 0.0
        zero = sum(1 for row in self.W1 for value in row if abs(value) < 1e-9)
        zero += sum(1 for row in self.W2 for value in row if abs(value) < 1e-9)
        return round(zero / total, 4)

    def weight_norm(self) -> float:
        total = sum(value * value for row in self.W1 for value in row)
        total += sum(value * value for row in self.W2 for value in row)
        return round(math.sqrt(total), 6)

    # ------------------------------------------------------------------ storage
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": MODEL_VERSION,
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "heads": list(self.head_ids),
            "architecture": architecture_info(self.head_ids),
            "W1": [[round(value, 6) for value in row] for row in self.W1],
            "b1": [round(value, 6) for value in self.b1],
            "W2": [[round(value, 6) for value in row] for row in self.W2],
            "b2": [round(value, 6) for value in self.b2],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Brain":
        # A full backup wraps the tensor payload in a `weights` object. Accept
        # both the wrapped and the bare form so callers cannot accidentally
        # reconstruct a random brain from a snapshot.
        if not payload.get("W1") and isinstance(payload.get("weights"), dict):
            payload = payload["weights"]
        heads = payload.get("heads")
        return cls(
            input_dim=int(payload.get("input_dim", len(FEATURE_NAMES))),
            hidden=int(payload.get("hidden", len(payload.get("W1") or []))),
            head_ids=list(heads) if heads else None,
            W1=payload.get("W1") or [],
            b1=payload.get("b1") or [],
            W2=payload.get("W2") or [],
            b2=payload.get("b2") or [],
        )


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

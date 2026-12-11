from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..brain.dataset import build_datasets
from ..brain.features import FEATURE_NAMES, extract_features
from .base import (
    AnalysisContext,
    Expert,
    Hypothesis,
    Oracle,
    OraclePrediction,
)


# A compact, stable subset of the immutable 0..51 stem. The neural scorer
# replaces part of the deterministic applicability rule gradually: it learns
# from real sandbox outcomes, not from its own predictions.
NEURAL_FEATURES: tuple[str, ...] = (
    "action:read",
    "action:stat",
    "action:list",
    "action:exec",
    "action:write",
    "action:hash",
    "action:search",
    "kind:file",
    "kind:dir",
    "kind:process",
    "kind:socket",
    "kind:mount",
    "kind:user",
    "kind:unknown",
    "goal:recon",
    "goal:privilege",
    "goal:network",
    "goal:defense",
    "path:depth",
    "size:log",
    "path:denied",
    "path:outside",
    "fs:is_file",
    "fs:is_dir",
    "action:mutating",
    "ctx:root_uid",
)
_INDICES = {name: FEATURE_NAMES.index(name) for name in NEURAL_FEATURES if name in FEATURE_NAMES}


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def select_features(vector: Sequence[float]) -> list[float]:
    return [float(vector[index]) if index < len(vector) else 0.0 for index in _INDICES.values()]


def features_for_sample(sample: Any) -> list[float]:
    return select_features(getattr(sample, "features", []) or [])


class NeuralScorer:
    """A tiny one-hidden-layer sigmoid scorer trained with plain SGD."""

    def __init__(
        self,
        input_dim: int | None = None,
        hidden: int = 12,
        *,
        seed: int = 12012,
    ) -> None:
        self.input_dim = int(input_dim or len(_INDICES))
        self.hidden = max(2, int(hidden))
        self.rng = random.Random(seed)
        scale = 1.0 / math.sqrt(max(1, self.input_dim))
        self.W1 = [
            [self.rng.uniform(-scale, scale) for _ in range(self.input_dim)]
            for _ in range(self.hidden)
        ]
        self.b1 = [0.0 for _ in range(self.hidden)]
        self.W2 = [self.rng.uniform(-scale, scale) for _ in range(self.hidden)]
        self.b2 = 0.0
        self._lock = threading.RLock()

    def predict(self, vector: Sequence[float]) -> float:
        hidden = self._hidden(vector)
        return _sigmoid(sum(w * h for w, h in zip(self.W2, hidden)) + self.b2)

    def _hidden(self, vector: Sequence[float]) -> list[float]:
        result: list[float] = []
        for index in range(self.hidden):
            row = self.W1[index]
            total = self.b1[index]
            for feature, value in zip(row, vector):
                total += feature * value
            result.append(math.tanh(total))
        return result

    def train(
        self,
        samples: Iterable[tuple[Sequence[float], float]],
        *,
        epochs: int = 40,
        lr: float = 0.1,
    ) -> float:
        rows = [(list(vector), float(label)) for vector, label in samples]
        if not rows:
            return 0.0
        with self._lock:
            for _ in range(max(1, int(epochs))):
                self.rng.shuffle(rows)
                for vector, label in rows:
                    hidden = self._hidden(vector)
                    z = sum(w * h for w, h in zip(self.W2, hidden)) + self.b2
                    p = _sigmoid(z)
                    dz = p - label
                    for index in range(self.hidden):
                        self.W2[index] -= lr * dz * hidden[index]
                    self.b2 -= lr * dz
                    for index in range(self.hidden):
                        dh = self.W2[index] * dz
                        dpre = dh * (1.0 - hidden[index] * hidden[index])
                        self.b1[index] -= lr * dpre
                        row = self.W1[index]
                        for feature, value in enumerate(vector):
                            row[feature] -= lr * dpre * value
        return self.evaluate(rows)["bce"]

    def evaluate(self, rows: Iterable[tuple[Sequence[float], float]]) -> dict[str, Any]:
        total = 0
        correct = 0
        bce = 0.0
        positives = 0
        predicted = 0
        for vector, label in rows:
            p = min(1.0 - 1e-9, max(1e-9, self.predict(vector)))
            total += 1
            bce -= label * math.log(p) + (1.0 - label) * math.log(1.0 - p)
            guess = 1.0 if p >= 0.5 else 0.0
            if guess == label:
                correct += 1
            positives += int(label >= 0.5)
            predicted += int(guess >= 0.5)
        return {
            "samples": total,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "bce": round(bce / total, 6) if total else 0.0,
            "positive_rate": round(positives / total, 4) if total else 0.0,
            "predicted_rate": round(predicted / total, 4) if total else 0.0,
        }

    def params(self) -> int:
        return self.hidden * self.input_dim + self.hidden + self.hidden + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NeuralScorer":
        scorer = cls(
            input_dim=int(payload.get("input_dim") or len(_INDICES)),
            hidden=int(payload.get("hidden") or 12),
        )
        scorer.W1 = payload.get("W1") or scorer.W1
        scorer.b1 = list(payload.get("b1") or scorer.b1)
        scorer.W2 = list(payload.get("W2") or scorer.W2)
        scorer.b2 = float(payload.get("b2") or 0.0)
        return scorer


class NeuralApplicabilityOracle(Oracle):
    """A learned applicability signal, trained on real sandbox outcomes."""

    id = "oracle_neural_applicability"
    name = "Neural applicability"
    target = "applicability"
    description = (
        "A small neural scorer trained on real sandbox outcomes; it estimates "
        "whether an action is likely to succeed for a target kind and goal."
    )
    version = "neural-0.1"
    weight = 0.16

    def __init__(self, scorer: NeuralScorer, metrics: dict[str, Any] | None = None) -> None:
        self.scorer = scorer
        self.metrics = dict(metrics or {})

    def metadata(self) -> dict[str, Any]:
        row = super().metadata()
        row.update(
            {
                "origin": "neural",
                "params": self.scorer.params(),
                "metrics": dict(self.metrics),
            }
        )
        return row

    def predict(
        self, hypothesis: Hypothesis, context: AnalysisContext
    ) -> OraclePrediction:
        sandbox = getattr(context, "sandbox", None)
        settings = getattr(sandbox, "settings", None)
        if settings is None:
            return OraclePrediction(
                oracle_id=self.id,
                target=hypothesis.action.target,
                value=None,
                confidence=0.0,
                rationale="neural applicability needs a live sandbox",
                score=0.0,
            )
        vector = extract_features(
            hypothesis.action.action,
            hypothesis.action.target,
            hypothesis.action.modifier,
            settings=settings,
            target_kind=hypothesis.target_kind,
            goal=context.goal,
        )
        probability = self.scorer.predict(select_features(vector))
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value=round(probability, 4),
            confidence=0.6,
            rationale=(
                "learned applicability "
                + ("high" if probability >= 0.5 else "low")
                + f" ({probability:.3f}) from real outcomes"
            ),
            details={"features": len(_INDICES), "params": self.scorer.params()},
            score=probability,
        )


def neural_path(settings: Any) -> Path:
    return Path(settings.neural_dir) / "applicability.json"


class NeuralExpert(Expert):
    """The first learned replacement for part of the deterministic recon rule.

    It uses the same applicability scorer as the oracle to pick a read-only
    action for a few graph nodes. It is gated by the same blind-tested artifact
    and falls back to the deterministic experts when the scorer is absent.
    """

    id = "neural_recon"
    name = "Neural recon"
    domain = "neural"
    description = (
        "A small learned policy that chooses the most likely successful "
        "read-only action for a candidate node, trained on real outcomes."
    )
    version = "neural-0.1"
    priority = 46
    handles = ("file", "dir", "process")
    tags = ("neural", "learned")

    def __init__(self, scorer: NeuralScorer, metrics: dict[str, Any] | None = None) -> None:
        self.scorer = scorer
        self.metrics = dict(metrics or {})
        self.actions = ("stat", "read", "hash", "list")

    def metadata(self) -> dict[str, Any]:
        row = super().metadata()
        row.update(
            {
                "origin": "neural",
                "params": self.scorer.params(),
                "metrics": dict(self.metrics),
            }
        )
        return row

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        sandbox = getattr(context, "sandbox", None)
        settings = getattr(sandbox, "settings", None)
        if settings is None:
            return []
        if context.focus is not None:
            candidates = [context.focus]
        else:
            candidates = [
                node
                for node in context.nodes()
                if node.kind in {"file", "dir", "process"}
            ][:8]
        result: list[Hypothesis] = []
        for node in candidates:
            target = context.actionable_path(node) or node.features.get("path")
            if not isinstance(target, str) or not target:
                continue
            scored = []
            for action in self.actions:
                features = extract_features(
                    action,
                    target,
                    {},
                    settings=settings,
                    target_kind=node.kind,
                    goal=context.goal,
                )
                probability = self.scorer.predict(select_features(features))
                scored.append((probability, action))
            probability, action = max(scored)
            if probability < 0.55:
                continue
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Neural {action}",
                    summary=(
                        f"Learned applicability {probability:.3f} for {action} "
                        f"on {node.label}."
                    ),
                    action=action,
                    target=target,
                    target_node=node,
                    tags=list(self.tags),
                    priority=self.priority - len(result) * 3,
                )
            )
            if len(result) >= 2:
                break
        return result


def load_neural_expert(settings: Any) -> NeuralExpert | None:
    path = neural_path(settings)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not payload.get("enabled"):
        return None
    try:
        scorer = NeuralScorer.from_dict(payload.get("scorer") or {})
    except (TypeError, ValueError):
        return None
    return NeuralExpert(scorer, payload.get("metrics") or {})


def neural_status(settings: Any) -> dict[str, Any]:
    path = neural_path(settings)
    if not path.exists():
        return {
            "ok": True,
            "enabled": False,
            "trained": False,
            "path": str(path),
            "features": list(NEURAL_FEATURES),
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ok": True, "enabled": False, "trained": False, "path": str(path)}
    scorer = payload.get("scorer") or {}
    return {
        "ok": True,
        "enabled": bool(payload.get("enabled")),
        "trained": True,
        "path": str(path),
        "metrics": payload.get("metrics") or {},
        "hidden": scorer.get("hidden"),
        "input_dim": scorer.get("input_dim"),
        "features": list(NEURAL_FEATURES),
        "updated_at": payload.get("updated_at"),
    }


def load_neural_oracle(settings: Any) -> NeuralApplicabilityOracle | None:
    path = neural_path(settings)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not payload.get("enabled"):
        return None
    try:
        scorer = NeuralScorer.from_dict(payload.get("scorer") or {})
    except (TypeError, ValueError):
        return None
    return NeuralApplicabilityOracle(scorer, payload.get("metrics") or {})


def train_applicability(
    settings: Any,
    sandbox: Any,
    *,
    seed: int = 12012,
    limit: int | None = None,
    epochs: int = 40,
    lr: float = 0.1,
    include_real: bool = True,
) -> dict[str, Any]:
    """Train the neural applicability scorer and persist it only if it passes.

    The gate is deterministic: the blind holdout (seed-separated, never used
    for gradients) must have both classes and at least 0.65 accuracy.
    """
    train, val, blind = build_datasets(
        settings, sandbox, seed=seed, limit=limit, include_real=include_real
    )
    train_rows = [
        (features_for_sample(sample), 1.0 if sample.allowed and sample.success else 0.0)
        for sample in train.samples
    ]
    val_rows = [
        (features_for_sample(sample), 1.0 if sample.allowed and sample.success else 0.0)
        for sample in val.samples
    ]
    blind_rows = [
        (features_for_sample(sample), 1.0 if sample.allowed and sample.success else 0.0)
        for sample in blind.samples
    ]
    scorer = NeuralScorer(len(_INDICES), hidden=12, seed=seed)
    if train_rows:
        scorer.train(train_rows + val_rows, epochs=epochs, lr=lr)
    blind_metrics = scorer.evaluate(blind_rows)
    train_metrics = scorer.evaluate(train_rows)
    classes = {label for _, label in blind_rows}
    enabled = (
        len(blind_rows) >= 8
        and len(classes) == 2
        and blind_metrics["accuracy"] >= 0.65
    )
    payload = {
        "version": "neural-0.1",
        "enabled": enabled,
        "created_at": time.time(),
        "updated_at": time.time(),
        "features": list(NEURAL_FEATURES),
        "metrics": {
            "train": train_metrics,
            "blind": blind_metrics,
            "gate": {
                "min_samples": 8,
                "both_classes": len(classes) == 2,
                "min_accuracy": 0.65,
            },
        },
        "scorer": scorer.to_dict(),
    }
    path = neural_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return {
        "ok": True,
        "enabled": enabled,
        "path": str(path),
        "params": scorer.params(),
        "metrics": payload["metrics"],
        "train_samples": len(train_rows),
        "blind_samples": len(blind_rows),
    }


def reset_neural(settings: Any) -> None:
    path = neural_path(settings)
    if path.exists():
        path.unlink()

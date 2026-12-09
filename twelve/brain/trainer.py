from __future__ import annotations

import math
import random
from typing import Any

from .dataset import Dataset, Sample
from .network import HEAD_IDS, Brain


def evaluate(brain: Brain, samples: list[Sample]) -> dict[str, Any]:
    if not samples:
        return _empty_metrics()
    total_loss = 0.0
    total = 0
    correct = 0
    per_head: dict[str, dict[str, Any]] = {
        head: {"count": 0, "correct": 0, "loss": 0.0, "positive": 0, "predicted": 0, "brier": 0.0}
        for head in HEAD_IDS
    }
    for sample in samples:
        _, outputs = brain.forward(sample.features)
        for head in HEAD_IDS:
            label = sample.labels.get(head)
            if label is None:
                continue
            probability = outputs[head]
            loss = _bce(probability, label)
            row = per_head[head]
            row["count"] += 1
            row["loss"] += loss
            row["brier"] += (probability - label) ** 2
            row["positive"] += int(label >= 0.5)
            row["predicted"] += int(probability >= 0.5)
            if (probability >= 0.5) == (label >= 0.5):
                row["correct"] += 1
            total_loss += loss
            total += 1
            correct += int((probability >= 0.5) == (label >= 0.5))
    for row in per_head.values():
        count = row["count"]
        row["accuracy"] = round(row["correct"] / count, 4) if count else 0.0
        row["loss"] = round(row["loss"] / count, 4) if count else 0.0
        row["brier"] = round(row["brier"] / count, 4) if count else 0.0
        row["positive_rate"] = round(row["positive"] / count, 4) if count else 0.0
        row["predicted_rate"] = round(row["predicted"] / count, 4) if count else 0.0
    applicability = per_head["oracle_applicability"]
    denied = [
        sample
        for sample in samples
        if sample.labels.get("oracle_applicability", 1.0) < 0.5
    ]
    denied_correct = 0
    for sample in denied:
        _, outputs = brain.forward(sample.features)
        denied_correct += int(outputs["oracle_applicability"] < 0.5)
    return {
        "loss": round(total_loss / total, 4) if total else 0.0,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "applicability_accuracy": applicability["accuracy"],
        "denied_accuracy": round(denied_correct / len(denied), 4) if denied else 0.0,
        "calibration_error": round(
            sum(
                abs(
                    sample.labels.get("oracle_applicability", 0.0)
                    - brain.forward(sample.features)[1]["oracle_applicability"]
                )
                for sample in samples
            )
            / len(samples),
            4,
        ),
        "per_head": per_head,
        "samples": len(samples),
    }


def train_network(
    brain: Brain,
    train: Dataset,
    val: Dataset,
    *,
    epochs: int = 30,
    lr: float = 0.08,
    batch_size: int = 16,
    seed: int = 1,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    rng = random.Random(seed)
    samples = list(train.samples)
    if not samples:
        return {"history": [], "best_epoch": 0, "best_val_loss": None}
    hidden = brain.hidden
    input_dim = brain.input_dim
    head_count = len(brain.head_ids)
    velocity = {
        "W1": [[0.0] * input_dim for _ in range(hidden)],
        "b1": [0.0] * hidden,
        "W2": [[0.0] * hidden for _ in range(head_count)],
        "b2": [0.0] * head_count,
    }
    best_brain = brain.clone()
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    epochs = max(1, min(200, int(epochs)))

    for epoch in range(1, epochs + 1):
        rng.shuffle(samples)
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            if not batch:
                continue
            grad_w1 = [[0.0] * input_dim for _ in range(hidden)]
            grad_b1 = [0.0] * hidden
            grad_w2 = [[0.0] * hidden for _ in range(head_count)]
            grad_b2 = [0.0] * head_count
            for sample in batch:
                activations = [
                    math.tanh(
                        brain.b1[index]
                        + sum(
                            weight * value
                            for weight, value in zip(brain.W1[index], sample.features)
                        )
                    )
                    for index in range(hidden)
                ]
                deltas: list[float] = []
                for head_index, head_id in enumerate(brain.head_ids):
                    logit = brain.b2[head_index] + sum(
                        weight * value
                        for weight, value in zip(brain.W2[head_index], activations)
                    )
                    probability = _sigmoid(logit)
                    label = sample.labels.get(head_id, 0.0)
                    loss = _bce(probability, label)
                    train_loss += loss
                    train_total += 1
                    train_correct += int((probability >= 0.5) == (label >= 0.5))
                    delta = probability - label
                    deltas.append(delta)
                    for neuron, value in enumerate(activations):
                        grad_w2[head_index][neuron] += delta * value
                    grad_b2[head_index] += delta
                for neuron in range(hidden):
                    hidden_delta = (
                        sum(
                            deltas[head] * brain.W2[head][neuron]
                            for head in range(head_count)
                        )
                        * (1.0 - activations[neuron] ** 2)
                    )
                    for feature, value in enumerate(sample.features):
                        grad_w1[neuron][feature] += hidden_delta * value
                    grad_b1[neuron] += hidden_delta
            scale = 1.0 / len(batch)
            _sgd_step(
                brain,
                velocity,
                grad_w1,
                grad_b1,
                grad_w2,
                grad_b2,
                scale,
                lr,
                momentum,
                weight_decay,
            )
        val_metrics = evaluate(brain, val.samples)
        train_metrics = evaluate(brain, samples)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_brain = brain.clone()
        # Keep the running network close to the best checkpoint on tiny data.
        if epoch - best_epoch > max(6, epochs // 4):
            brain = best_brain.clone()
            velocity = {
                "W1": [[0.0] * input_dim for _ in range(hidden)],
                "b1": [0.0] * hidden,
                "W2": [[0.0] * hidden for _ in range(head_count)],
                "b2": [0.0] * head_count,
            }

    if best_val_loss < float("inf"):
        brain.W1 = [list(row) for row in best_brain.W1]
        brain.b1 = list(best_brain.b1)
        brain.W2 = [list(row) for row in best_brain.W2]
        brain.b2 = list(best_brain.b2)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 4),
    }


def _sgd_step(
    brain: Brain,
    velocity: dict[str, Any],
    grad_w1: list[list[float]],
    grad_b1: list[float],
    grad_w2: list[list[float]],
    grad_b2: list[float],
    scale: float,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> None:
    hidden = brain.hidden
    for index in range(hidden):
        for feature in range(brain.input_dim):
            gradient = grad_w1[index][feature] * scale + weight_decay * brain.W1[index][feature]
            velocity["W1"][index][feature] = (
                momentum * velocity["W1"][index][feature] - lr * gradient
            )
            brain.W1[index][feature] += velocity["W1"][index][feature]
        gradient = grad_b1[index] * scale
        velocity["b1"][index] = momentum * velocity["b1"][index] - lr * gradient
        brain.b1[index] += velocity["b1"][index]
    for head in range(len(brain.head_ids)):
        for neuron in range(hidden):
            gradient = grad_w2[head][neuron] * scale + weight_decay * brain.W2[head][neuron]
            velocity["W2"][head][neuron] = (
                momentum * velocity["W2"][head][neuron] - lr * gradient
            )
            brain.W2[head][neuron] += velocity["W2"][head][neuron]
        gradient = grad_b2[head] * scale
        velocity["b2"][head] = momentum * velocity["b2"][head] - lr * gradient
        brain.b2[head] += velocity["b2"][head]


def _bce(probability: float, label: float) -> float:
    probability = max(1e-6, min(1.0 - 1e-6, probability))
    return -(label * math.log(probability) + (1.0 - label) * math.log(1.0 - probability))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _empty_metrics() -> dict[str, Any]:
    return {
        "loss": 0.0,
        "accuracy": 0.0,
        "applicability_accuracy": 0.0,
        "denied_accuracy": 0.0,
        "calibration_error": 0.0,
        "per_head": {},
        "samples": 0,
    }

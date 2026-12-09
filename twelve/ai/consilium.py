from __future__ import annotations

import math
from typing import Any

from .base import AnalysisContext, Hypothesis, Oracle, OraclePrediction


class Consilium:
    """Static oracle consilium.

    No training is involved in Phase 1. Each oracle emits a prediction, a
    confidence and a normalized score. The consilium combines them, measures
    disagreement, and turns that into a verdict and an uncertainty estimate.
    """

    def __init__(self, oracles: list[Oracle]) -> None:
        self.oracles = oracles

    def evaluate(
        self,
        hypotheses: list[Hypothesis],
        context: AnalysisContext,
    ) -> tuple[list[Hypothesis], dict[str, Any]]:
        per_oracle: dict[str, list[OraclePrediction]] = {oracle.id: [] for oracle in self.oracles}
        uncertainty_rows: list[dict[str, Any]] = []

        for hypothesis in hypotheses:
            predictions: dict[str, OraclePrediction] = {}
            for oracle in self.oracles:
                try:
                    prediction = oracle.predict(hypothesis, context)
                except Exception as exc:  # keep one oracle failure from breaking analysis
                    prediction = OraclePrediction(
                        oracle_id=oracle.id,
                        target=hypothesis.action.target,
                        value=None,
                        confidence=0.0,
                        rationale=f"oracle failed: {type(exc).__name__}: {exc}",
                        score=0.0,
                    )
                predictions[oracle.id] = prediction
                per_oracle[oracle.id].append(prediction)

            hypothesis.oracles = {
                oracle_id: prediction.to_dict()
                for oracle_id, prediction in predictions.items()
            }
            metrics = self._combine(hypothesis, predictions)
            hypothesis.score = metrics["score"]
            hypothesis.verdict = metrics["verdict"]
            hypothesis.consilium = metrics
            if metrics["uncertainty"] >= 0.5:
                uncertainty_rows.append(
                    {
                        "hypothesis_id": hypothesis.id,
                        "title": hypothesis.title,
                        "uncertainty": metrics["uncertainty"],
                        "disagreement": metrics["disagreement"],
                    }
                )

        uncertainty_rows.sort(key=lambda row: row["uncertainty"], reverse=True)
        summary = self._summary(hypotheses, per_oracle, uncertainty_rows)
        return hypotheses, summary

    def routing_hint(self, summary: dict[str, Any]) -> dict[str, Any]:
        """A small feedback signal for the router. It never changes predictions."""
        return {
            "agreement": summary.get("agreement", 0.0),
            "uncertainty": summary.get("uncertainty", 0.0),
            "recommended": summary.get("verdicts", {}).get("recommend", 0),
            "action": "prefer_inspection" if summary.get("uncertainty", 0.0) > 0.55 else "continue",
        }

    def _combine(
        self,
        hypothesis: Hypothesis,
        predictions: dict[str, OraclePrediction],
    ) -> dict[str, Any]:
        weighted_scores = 0.0
        weight_sum = 0.0
        confidences: list[float] = []
        scores: list[float] = []
        for oracle in self.oracles:
            prediction = predictions.get(oracle.id)
            if prediction is None:
                continue
            weight = max(0.0, float(oracle.weight))
            weighted_scores += prediction.score * weight
            weight_sum += weight
            confidences.append(_clamp(prediction.confidence))
            scores.append(_clamp(prediction.score))

        score = weighted_scores / weight_sum if weight_sum else 0.0
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        disagreement = _spread(scores)
        uncertainty = _clamp((1.0 - confidence) + 0.45 * disagreement)

        applicability = predictions.get("oracle_applicability")
        allowed = True
        if applicability is not None and isinstance(applicability.value, dict):
            allowed = bool(applicability.value.get("allowed", True))

        if not allowed:
            verdict = "reject"
            score = 0.0
        elif score >= 0.72 and uncertainty <= 0.46:
            verdict = "recommend"
        elif score >= 0.46:
            verdict = "inspect"
        else:
            verdict = "low_value"

        priority_boost = _clamp(hypothesis.priority / 100) * 0.04
        score = _clamp(score + priority_boost)
        if not allowed:
            score = 0.0
        elif verdict == "recommend":
            score = max(score, 0.72)
        elif verdict == "inspect":
            score = max(score, 0.46)

        return {
            "score": round(score, 4),
            "confidence": round(confidence, 4),
            "disagreement": round(disagreement, 4),
            "uncertainty": round(uncertainty, 4),
            "agreement": round(1.0 - disagreement, 4),
            "verdict": verdict,
            "applicable": allowed,
            "oracle_count": len(predictions),
            "votes": {
                oracle_id: prediction.score
                for oracle_id, prediction in predictions.items()
            },
        }

    def _summary(
        self,
        hypotheses: list[Hypothesis],
        per_oracle: dict[str, list[OraclePrediction]],
        uncertainty_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        verdicts = {"recommend": 0, "inspect": 0, "low_value": 0, "reject": 0}
        for hypothesis in hypotheses:
            verdicts[hypothesis.verdict] = verdicts.get(hypothesis.verdict, 0) + 1

        if hypotheses:
            mean_score = sum(hypothesis.score for hypothesis in hypotheses) / len(hypotheses)
            mean_confidence = sum(
                hypothesis.consilium.get("confidence", 0.0) for hypothesis in hypotheses
            ) / len(hypotheses)
            mean_disagreement = sum(
                hypothesis.consilium.get("disagreement", 0.0) for hypothesis in hypotheses
            ) / len(hypotheses)
            mean_uncertainty = sum(
                hypothesis.consilium.get("uncertainty", 0.0) for hypothesis in hypotheses
            ) / len(hypotheses)
        else:
            mean_score = mean_confidence = mean_disagreement = mean_uncertainty = 0.0

        oracle_stats: dict[str, Any] = {}
        for oracle in self.oracles:
            predictions = per_oracle.get(oracle.id, [])
            if predictions:
                oracle_stats[oracle.id] = {
                    "count": len(predictions),
                    "mean_confidence": round(
                        sum(_clamp(item.confidence) for item in predictions) / len(predictions), 4
                    ),
                    "mean_score": round(
                        sum(_clamp(item.score) for item in predictions) / len(predictions), 4
                    ),
                }
            else:
                oracle_stats[oracle.id] = {"count": 0, "mean_confidence": 0.0, "mean_score": 0.0}

        top = max(hypotheses, key=lambda item: item.score, default=None)
        return {
            "hypotheses": len(hypotheses),
            "verdicts": verdicts,
            "mean_score": round(mean_score, 4),
            "mean_confidence": round(mean_confidence, 4),
            "disagreement": round(mean_disagreement, 4),
            "uncertainty": round(mean_uncertainty, 4),
            "agreement": round(1.0 - mean_disagreement, 4),
            "oracles": oracle_stats,
            "top_hypothesis": {
                "id": top.id,
                "title": top.title,
                "score": top.score,
                "verdict": top.verdict,
            }
            if top
            else None,
            "uncertain": uncertainty_rows[:8],
        }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _spread(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    # Raw standard deviation is the clearest disagreement signal; scale it a bit
    # so a five-oracle consilium uses most of the [0, 1] interval.
    return _clamp(math.sqrt(variance) * 2.2)

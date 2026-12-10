from __future__ import annotations

import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from twelve.brain.features import BASE_FEATURE_DIM, FEATURE_NAMES, extract_features
from twelve.brain.network import Brain
from twelve.config import Settings
from twelve.sandbox import Sandbox

from tests.benchmark_vs_llm import (
    binary_metrics,
    build_prompt,
    parse_yes_no,
    stratified_subset,
)


class BenchmarkUtilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings()
        self.sandbox = Sandbox(self.settings)

    def _sample(self, *, action="read", success=True, allowed=True, target="/proc/self/status"):
        features = extract_features(
            action,
            target,
            {"content": "x"} if action == "write" else {},
            settings=self.settings,
            target_kind="process",
            goal="recon",
        )
        return SimpleNamespace(
            action=action,
            target=target,
            modifier={"content": "x"} if action == "write" else {},
            goal="recon",
            target_kind="process",
            features=features,
            allowed=allowed,
            success=success,
        )

    def test_yes_no_parser(self) -> None:
        self.assertIs(parse_yes_no("YES"), True)
        self.assertIs(parse_yes_no("no, because the parent is missing"), False)
        self.assertIs(parse_yes_no("The answer is YES."), True)
        self.assertIsNone(parse_yes_no("maybe"))
        self.assertIsNone(parse_yes_no(""))

    def test_binary_metrics_are_balanced(self) -> None:
        metrics = binary_metrics(
            [(True, True), (True, False), (False, False), (False, True)]
        )
        self.assertEqual(metrics.total, 4)
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.balanced_accuracy, 0.5)
        self.assertEqual(metrics.true_positive, 1)
        self.assertEqual(metrics.false_negative, 1)
        self.assertEqual(metrics.true_negative, 1)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)

    def test_stratified_subset_is_deterministic_and_balanced(self) -> None:
        samples = [
            self._sample(action=action, success=success)
            for action in ("read", "write", "list", "stat", "exec")
            for success in (True, False)
            for _ in range(3)
        ]
        first = stratified_subset(samples, 10)
        second = stratified_subset(samples, 10)
        self.assertEqual(
            [(item.action, item.success) for item in first],
            [(item.action, item.success) for item in second],
        )
        self.assertEqual(len(first), 10)
        self.assertEqual({item.success for item in first}, {True, False})

    def test_prompt_carries_policy_and_target_facts(self) -> None:
        prompt = build_prompt(self._sample(), self.settings, self.sandbox)
        self.assertIn("YES or NO", prompt)
        self.assertIn("action=read", prompt)
        self.assertIn("target='/proc/self/status'", prompt)
        self.assertIn("inside_proc=True", prompt)
        self.assertIn(str(self.settings.sandbox_work), prompt)
        self.assertIn(str(self.settings.max_write_bytes), prompt)

    def test_fixed_feature_count_is_documented(self) -> None:
        self.assertEqual(BASE_FEATURE_DIM, 52)
        self.assertEqual(len(FEATURE_NAMES), 80)

    def test_brain_forward_latency_budget(self) -> None:
        brain = Brain(seed=7)
        vector = [0.0] * len(FEATURE_NAMES)
        for _ in range(50):
            brain.forward(vector)
        started = time.perf_counter()
        for _ in range(500):
            brain.forward(vector)
        mean_ms = (time.perf_counter() - started) * 1000.0 / 500
        # Very generous: the current implementation is ~0.05 ms per forward.
        self.assertLess(mean_ms, 5.0, f"forward pass too slow: {mean_ms:.3f} ms")


if __name__ == "__main__":
    unittest.main()

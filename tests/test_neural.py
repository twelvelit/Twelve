from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve import primitives
from twelve.ai.base import ActionSpec, AnalysisContext, Hypothesis
from twelve.ai.engine import ExpertSystem
from twelve.ai.neural import (
    NeuralScorer,
    load_neural_expert,
    load_neural_oracle,
    neural_status,
    reset_neural,
    select_features,
    train_applicability,
)
from twelve.architecture import reset_registry
from twelve.config import Settings
from twelve.model import Graph
from twelve.sandbox import Sandbox


def make_settings(root: Path) -> Settings:
    base = Settings()
    return replace(
        base,
        project_root=root,
        runtime_dir=root / ".twelve",
        snapshot_dir=root / ".twelve" / "snapshots",
        delta_dir=root / ".twelve" / "deltas",
        log_dir=root / ".twelve" / "logs",
        sandbox_work=root / ".twelve" / "sandbox" / "work",
        brain_dir=root / ".twelve" / "brain",
        workspace_dir=root / ".twelve" / "workspace",
        chat_dir=root / ".twelve" / "chat",
        self_dir=root / ".twelve" / "self",
        language_dir=root / ".twelve" / "language",
        neural_dir=root / ".twelve" / "neural",
        allowed_roots=(root,),
        fs_roots=(root,),
        enable_llm_audit=False,
        enable_dialogue_teacher=False,
    )


class NeuralScorerTests(unittest.TestCase):
    def test_scorer_learns_a_simple_mapping(self) -> None:
        scorer = NeuralScorer(input_dim=3, hidden=6, seed=1)
        rows = [
            ([1.0, 0.0, 0.0], 1.0),
            ([0.9, 0.1, 0.0], 1.0),
            ([0.0, 1.0, 0.0], 0.0),
            ([0.0, 0.0, 1.0], 0.0),
        ]
        before = scorer.evaluate(rows)["accuracy"]
        scorer.train(rows, epochs=220, lr=0.2)
        after = scorer.evaluate(rows)["accuracy"]
        self.assertGreaterEqual(after, before)
        self.assertGreater(scorer.predict([1.0, 0.0, 0.0]), 0.5)
        self.assertLess(scorer.predict([0.0, 1.0, 0.0]), 0.5)

    def test_select_features_is_stable_and_bounded(self) -> None:
        from twelve.brain.features import FEATURE_NAMES

        vector = [0.0 for _ in FEATURE_NAMES]
        vector[FEATURE_NAMES.index("action:read")] = 1.0
        vector[FEATURE_NAMES.index("kind:file")] = 1.0
        selected = select_features(vector)
        self.assertEqual(len(selected), len(select_features(vector)))
        self.assertIn(1.0, selected)


class NeuralOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="twelve-neural-"))
        self.settings = make_settings(self.root)
        self.settings.ensure_dirs()
        (self.root / "README.md").write_text("twelve\n", encoding="utf-8")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(primitives.reset_dynamic)
        self.addCleanup(reset_registry)
        reset_registry()
        primitives.reset_dynamic()
        self.sandbox = Sandbox(self.settings)

    def test_untrained_status_and_missing_oracle(self) -> None:
        status = neural_status(self.settings)
        self.assertFalse(status["enabled"])
        self.assertFalse(status["trained"])
        self.assertIsNone(load_neural_oracle(self.settings))

    def test_training_writes_metrics_and_gate(self) -> None:
        result = train_applicability(
            self.settings,
            self.sandbox,
            seed=5,
            limit=80,
            epochs=40,
            include_real=False,
        )
        self.assertTrue(result["ok"])
        self.assertGreater(result["blind_samples"], 0)
        self.assertIsInstance(result["enabled"], bool)
        status = neural_status(self.settings)
        self.assertTrue(status["trained"])
        self.assertIn("blind", status["metrics"])

    def test_enabled_oracle_scores_a_hypothesis(self) -> None:
        train_applicability(
            self.settings,
            self.sandbox,
            seed=5,
            limit=80,
            epochs=40,
            include_real=False,
        )
        oracle = load_neural_oracle(self.settings)
        if oracle is None:
            self.skipTest("the deterministic gate kept the scorer disabled")
        hypothesis = Hypothesis(
            id="h1",
            expert_id="e1",
            title="read",
            summary="read a file",
            action=ActionSpec(action="read", target=str(self.root / "README.md")),
            target_kind="file",
        )
        prediction = oracle.predict(hypothesis, AnalysisContext(Graph(), sandbox=self.sandbox))
        self.assertEqual(prediction.oracle_id, "oracle_neural_applicability")
        self.assertGreaterEqual(prediction.value, 0.0)
        self.assertLessEqual(prediction.value, 1.0)

    def test_engine_appends_the_neural_oracle_when_enabled(self) -> None:
        train_applicability(
            self.settings,
            self.sandbox,
            seed=5,
            limit=80,
            epochs=40,
            include_real=False,
        )
        oracle = load_neural_oracle(self.settings)
        if oracle is None:
            self.skipTest("the deterministic gate kept the scorer disabled")
        system = ExpertSystem(self.settings, self.sandbox)
        oracle_ids = {item.id for item in system.oracles}
        self.assertIn("oracle_neural_applicability", oracle_ids)
        expert_ids = {item.id for item in system.experts}
        self.assertIn("neural_recon", expert_ids)

    def test_neural_expert_proposes_bounded_read_only_actions(self) -> None:
        train_applicability(
            self.settings,
            self.sandbox,
            seed=5,
            limit=80,
            epochs=40,
            include_real=False,
        )
        expert = load_neural_expert(self.settings)
        if expert is None:
            self.skipTest("the deterministic gate kept the scorer disabled")
        path = self.root / "note.txt"
        path.write_text("hello\n", encoding="utf-8")
        graph = Graph()
        graph.add_node(
            "file",
            str(path),
            "note.txt",
            {"path": str(path), "size": 6, "is_dir": False},
        )
        hypotheses = expert.analyze(AnalysisContext(graph, sandbox=self.sandbox))
        self.assertIsInstance(hypotheses, list)
        for hypothesis in hypotheses:
            self.assertIn(hypothesis.action.action, {"stat", "read", "hash", "list"})
            self.assertTrue(hypothesis.action.target)

    def test_reset_removes_the_artifact(self) -> None:
        train_applicability(
            self.settings,
            self.sandbox,
            seed=5,
            limit=40,
            epochs=10,
            include_real=False,
        )
        reset_neural(self.settings)
        self.assertFalse(neural_status(self.settings)["trained"])


if __name__ == "__main__":
    unittest.main()

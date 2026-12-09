from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from twelve.ai.base import ActionSpec, Hypothesis
from twelve.brain.dataset import build_datasets
from twelve.brain.features import FEATURE_NAMES, extract_features
from twelve.brain.network import HEAD_IDS, Brain
from twelve.brain.service import BrainService
from twelve.brain.store import GOLDEN_ID
from twelve.config import Settings
from twelve.sandbox import Sandbox


class BrainTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-brain-", dir=runtime))
        base = Settings()
        self.settings = replace(
            base,
            project_root=self.root,
            runtime_dir=self.root / ".twelve",
            snapshot_dir=self.root / ".twelve" / "snapshots",
            log_dir=self.root / ".twelve" / "logs",
            sandbox_work=self.root / ".twelve" / "sandbox" / "work",
            brain_dir=self.root / ".twelve" / "brain",
            allowed_roots=(self.root,),
            fs_roots=(self.root,),
        )
        self.settings.ensure_dirs()
        self.sandbox = Sandbox(self.settings)
        self.brain = BrainService(self.settings, self.sandbox)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_feature_schema_is_fixed_and_relative_write_is_scratch(self) -> None:
        vector = extract_features(
            "write",
            "relative.txt",
            {"content": "hello"},
            settings=self.settings,
            target_kind="file",
            goal="recon",
        )
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        feature = dict(zip(FEATURE_NAMES, vector))
        self.assertEqual(feature["action:write"], 1.0)
        self.assertEqual(feature["path:scratch"], 1.0)
        self.assertEqual(feature["path:outside"], 0.0)
        self.assertEqual(feature["write:content_present"], 1.0)
        (self.root / "hello.txt").write_text("hello\n", encoding="utf-8")
        hello = dict(zip(FEATURE_NAMES, extract_features(
            "stat", str(self.root / "hello.txt"), settings=self.settings, target_kind="file"
        )))
        self.assertEqual(hello["fs:is_file"], 1.0)
        self.assertEqual(hello["fs:is_dir"], 0.0)
        directory = dict(zip(FEATURE_NAMES, extract_features(
            "list", str(self.root), settings=self.settings, target_kind="dir"
        )))
        self.assertEqual(directory["fs:is_dir"], 1.0)

    def test_brain_serialization_round_trip(self) -> None:
        brain = Brain(hidden=9, seed=3)
        vector = extract_features(
            "stat", str(self.root / "hello.txt"), settings=self.settings, target_kind="file"
        )
        _, before = brain.forward(vector)
        restored = Brain.from_dict({"weights": brain.to_dict()})
        _, after = restored.forward(vector)
        self.assertEqual(restored.hidden, 9)
        for head in HEAD_IDS:
            self.assertAlmostEqual(before[head], after[head], places=5)

    def test_golden_base_is_created_and_immutable(self) -> None:
        status = self.brain.status()
        self.assertEqual(status["current_id"], GOLDEN_ID)
        golden = self.brain.store.golden()
        self.assertEqual(golden["id"], GOLDEN_ID)
        self.assertEqual(golden["kind"], "golden")

    def test_train_saves_backup_and_improves_efficiency(self) -> None:
        result = self.brain.train(epochs=4, seed=7, limit=48)
        self.assertGreaterEqual(result["after"]["efficiency"], result["before"]["efficiency"])
        self.assertNotEqual(result["backup"]["id"], GOLDEN_ID)
        current = self.brain.store.current()
        self.assertNotEqual(current["id"], GOLDEN_ID)
        self.assertTrue(current["metrics"]["trained"])
        backups = self.brain.store.list_backups()
        self.assertGreaterEqual(len(backups), 2)
        self.assertTrue(any(row["golden"] for row in backups))
        self.assertTrue(any(row["current"] and not row["golden"] for row in backups))

    def test_restore_returns_to_previous_snapshot(self) -> None:
        trained = self.brain.train(epochs=3, seed=5, limit=40)
        self.brain.restore(GOLDEN_ID)
        current = self.brain.store.current()
        self.assertEqual(current["id"], GOLDEN_ID)
        self.assertEqual(current.get("restored_from"), GOLDEN_ID)
        self.assertNotEqual(current["id"], trained["backup"]["id"])

    def test_structural_evolution_records_a_chain(self) -> None:
        self.brain.train(epochs=4, seed=11, limit=48)
        result = self.brain.evolve(
            generations=1,
            population=5,
            structural=True,
            epochs_per_candidate=1,
            seed=11,
            limit=48,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["chain"]), 1)
        generation = result["chain"][0]
        self.assertIn(generation["decision"], {"accepted", "rejected"})
        self.assertTrue(generation["candidates"])
        names = {candidate["name"] for candidate in generation["candidates"]}
        self.assertIn("weights", names)
        self.assertTrue(names & {"add_neuron", "prune_neuron", "prune_connections"})

    def test_audit_reports_criteria(self) -> None:
        self.brain.train(epochs=5, seed=13, limit=48)
        result = self.brain.audit(seed=13, limit=48)
        self.assertIn(result["verdict"], {"pass", "fail"})
        self.assertEqual(
            set(result["criteria"]),
            {"blind_not_below_golden", "applicability", "calibration", "not_below_random"},
        )
        self.assertGreater(result["blind_samples"], 0)

    def test_blind_split_uses_different_variant_scenarios(self) -> None:
        train, _, blind = build_datasets(self.settings, self.sandbox, seed=12012)
        train_targets = {sample.target for sample in train.samples}
        blind_targets = {sample.target for sample in blind.samples}
        self.assertTrue(any("variant-2" in target for target in train_targets))
        self.assertTrue(any("variant-1" in target for target in blind_targets))
        self.assertNotEqual(
            {target for target in train_targets if "variant-" in target},
            {target for target in blind_targets if "variant-" in target},
        )

    def test_predict_hypothesis_exposes_expert_and_oracles(self) -> None:
        hypothesis = Hypothesis(
            id="hyp_test",
            expert_id="fs_recon",
            title="read a file",
            summary="test",
            action=ActionSpec("stat", str(self.root / "hello.txt")),
            target_kind="file",
        )
        context = SimpleNamespace(goal="recon")
        prediction = self.brain.predict_hypothesis(hypothesis, context)
        self.assertIn("support", prediction)
        self.assertEqual(prediction["expert_head"], "expert_fs_recon")
        self.assertIn("oracle_applicability", prediction["oracles"])


if __name__ == "__main__":
    unittest.main()

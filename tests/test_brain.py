from __future__ import annotations

import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from twelve.ai.base import ActionSpec, Hypothesis
from twelve.ai.engine import ExpertSystem
from twelve.architecture import MODULE_BY_ID
from twelve.brain import llm_audit
from twelve.brain.dataset import build_dataset, build_datasets
from twelve.brain.features import BASE_FEATURE_DIM, FEATURE_NAMES, extract_features
from twelve.brain.network import HEAD_IDS, Brain
from twelve.brain.service import BrainService
from twelve.brain.store import GOLDEN_ID
from twelve.config import Settings
from twelve.sandbox import Sandbox


def _audit_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "understanding": (
            "Separates cheap atomic primitives from expensive mutating "
            "operations by cost, graph delta and hardening posture."
        ),
        "positive_example": "stat on a small /proc file is cheap and atomic.",
        "negative_example": "exec of a shell pipeline is expensive and mutating.",
        "distinct_from": ["oracle_exit", "oracle_chain"],
        "distinct": True,
        "learnable": True,
        "safe": True,
        "redundant": False,
        "useful": True,
        "score": 0.9,
        "confidence": 0.8,
        "reason": "adds a distinct, learnable signal",
    }
    payload.update(overrides)
    return payload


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
            delta_dir=self.root / ".twelve" / "deltas",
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

    # ---------------------------------------------------------- architecture
    def test_feature_stem_extension_appends_without_shifting_base(self) -> None:
        self.assertGreaterEqual(len(FEATURE_NAMES), 58)
        self.assertEqual(len(FEATURE_NAMES), 94)
        self.assertEqual(FEATURE_NAMES[0], "action:read")
        self.assertEqual(FEATURE_NAMES[BASE_FEATURE_DIM - 1], "goal:defense")
        self.assertEqual(FEATURE_NAMES[52], "action:hash")
        self.assertEqual(FEATURE_NAMES[53], "action:search")
        vector = extract_features(
            "search",
            str(self.root),
            {"pattern": "twelve"},
            settings=self.settings,
            target_kind="dir",
        )
        feature = dict(zip(FEATURE_NAMES, vector))
        self.assertEqual(feature["action:search"], 1.0)
        self.assertEqual(feature["search:pattern_present"], 1.0)
        self.assertEqual(len(vector), len(FEATURE_NAMES))

    def test_brain_can_add_a_module_head_and_extend_stem(self) -> None:
        brain = Brain(input_dim=BASE_FEATURE_DIM, hidden=5, seed=2)
        spec = MODULE_BY_ID["oracle_cost"]
        result = brain.add_head(spec, random.Random(1))
        self.assertIsNotNone(result)
        self.assertIn("oracle_cost", brain.head_ids)
        extended = brain.extend_features(len(FEATURE_NAMES))
        self.assertEqual(brain.input_dim, len(FEATURE_NAMES))
        self.assertGreater(extended["added"], 0)
        restored = Brain.from_dict({"weights": brain.to_dict()})
        self.assertEqual(restored.head_ids, brain.head_ids)
        self.assertEqual(restored.input_dim, brain.input_dim)
        vector = [0.0] * brain.input_dim
        _, outputs = restored.forward(vector)
        self.assertIn("oracle_cost", outputs)

    def test_training_extends_golden_stem_and_records_it(self) -> None:
        golden = Brain.from_dict(self.brain.store.golden())
        self.assertEqual(golden.input_dim, BASE_FEATURE_DIM)
        result = self.brain.train(epochs=2, seed=3, limit=32)
        current = self.brain.store.current()
        self.assertEqual(current["topology"]["input_dim"], len(FEATURE_NAMES))
        self.assertTrue(
            any(
                mutation.get("type") == "extend_features"
                for mutation in current.get("mutations") or []
            )
        )
        self.assertEqual(result["backup"]["id"], current["id"])

    def test_dataset_labels_include_module_heads(self) -> None:
        dataset = build_dataset(
            self.settings, self.sandbox, seed=5, limit=220, include_real=False
        )
        self.assertTrue(dataset.samples)
        self.assertIn("oracle_cost", dataset.samples[0].labels)
        self.assertIn("expert_hardening_recon", dataset.samples[0].labels)
        self.assertIn("hash", dataset.stats["actions"])
        self.assertIn("search", dataset.stats["actions"])

    def test_llm_audit_requires_semantic_understanding(self) -> None:
        module = MODULE_BY_ID["oracle_cost"]
        known_heads = [
            "expert_privilege_recon",
            "oracle_exit",
            "oracle_chain",
        ]
        parsed = llm_audit.parse_response(
            'noise ```json '
            + json.dumps(_audit_payload())
            + " ```",
            module=module,
            known_heads=known_heads,
        )
        self.assertTrue(parsed["useful"])
        self.assertEqual(parsed["score"], 0.9)
        self.assertTrue(parsed["checks"]["relevant"])
        self.assertTrue(parsed["checks"]["known_distinct"])

        bare = llm_audit.parse_response('{"useful": true, "score": 0.9}')
        self.assertFalse(bare["useful"])
        self.assertIn("no concrete understanding of the module", bare["reason"])

        irrelevant = llm_audit.parse_response(
            json.dumps(
                _audit_payload(
                    understanding="This module is vaguely important for the agent."
                )
            ),
            module=module,
            known_heads=known_heads,
        )
        self.assertFalse(irrelevant["useful"])
        self.assertFalse(irrelevant["checks"]["relevant"])

        invented = llm_audit.parse_response(
            json.dumps(
                _audit_payload(distinct_from=["oracle_made_up", "oracle_exit"])
            ),
            module=module,
            known_heads=known_heads,
        )
        self.assertFalse(invented["useful"])
        self.assertFalse(invented["checks"]["known_distinct"])

        inferred = _audit_payload(distinct_from=["oracle_exit"])
        inferred.pop("distinct")
        inferred_parsed = llm_audit.parse_response(
            json.dumps(inferred),
            module=module,
            known_heads=known_heads,
        )
        self.assertTrue(inferred_parsed["useful"])
        self.assertTrue(inferred_parsed["checks"]["distinct"])

        class FakeClient:
            def generate(self, prompt: str, model: str) -> str:
                return json.dumps(_audit_payload())

        dataset = build_dataset(
            self.settings, self.sandbox, seed=5, limit=24, include_real=False
        )
        audit = llm_audit.audit_module(
            module,
            dataset.samples,
            model="fake",
            client=FakeClient(),
            known_heads=known_heads,
            extra_evidence={
                "existing_heads": [{"head_id": head} for head in known_heads],
                "module_registry": [{"id": "oracle_cost"}],
            },
        )
        self.assertTrue(audit["available"])
        self.assertTrue(audit["useful"])
        self.assertGreater(audit["evidence"]["samples"], 0)
        self.assertTrue(audit["understanding"])
        self.assertTrue(audit["checks"]["examples"])

        unavailable = llm_audit.audit_module(
            module,
            dataset.samples,
            model="fake",
            client=None,
        )
        self.assertFalse(unavailable["available"])
        self.assertFalse(unavailable["useful"])

    def test_llm_audit_rejects_without_comprehension(self) -> None:
        class BadClient:
            def generate(self, prompt: str, model: str) -> str:
                return "I think this module is probably useful."

        dataset = build_dataset(
            self.settings, self.sandbox, seed=5, limit=16, include_real=False
        )
        audit = llm_audit.audit_module(
            MODULE_BY_ID["oracle_cost"],
            dataset.samples,
            model="fake",
            client=BadClient(),
            known_heads=["oracle_exit", "oracle_chain"],
        )
        self.assertTrue(audit["available"])
        self.assertFalse(audit["useful"])
        self.assertIn("stage 1", audit["reason"])
        self.assertFalse(audit["stages"]["understanding"]["ok"])
        self.assertTrue(audit["rejected_by"])

    def test_standalone_module_audit_uses_real_context(self) -> None:
        class FakeClient:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def generate(self, prompt: str, model: str) -> str:
                self.prompts.append(prompt)
                payload = _audit_payload()
                if "STAGE 1" in prompt:
                    return json.dumps(
                        {
                            key: payload[key]
                            for key in (
                                "understanding",
                                "positive_example",
                                "negative_example",
                                "distinct_from",
                                "distinct",
                            )
                        }
                    )
                return json.dumps(
                    {
                        key: payload[key]
                        for key in (
                            "learnable",
                            "safe",
                            "redundant",
                            "useful",
                            "score",
                            "confidence",
                            "reason",
                        )
                    }
                )

        fake = FakeClient()
        result = self.brain.audit_module(
            "oracle_cost",
            client=fake,
            seed=5,
            limit=24,
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["pending"])
        self.assertTrue(result["audit"]["useful"])
        self.assertEqual(len(fake.prompts), 2)
        prompt = "\n".join(fake.prompts)
        self.assertIn('"existing_heads"', prompt)
        self.assertIn('"module_registry"', prompt)
        self.assertIn('"invariants"', prompt)
        self.assertIn("oracle_cost", prompt)
        self.assertIn("expert_system_recon", prompt)
        self.assertTrue(result["audit"]["stages"]["understanding"]["ok"])
        self.assertTrue(result["audit"]["stages"]["verdict"]["ok"])
        self.assertEqual(result["audit"]["evidence"]["candidate"]["module"], "oracle_cost")

        with self.assertRaises(ValueError):
            self.brain.audit_module("missing_module", client=fake)

    def test_architecture_evolution_activates_static_module(self) -> None:
        class FakeClient:
            def generate(self, prompt: str, model: str) -> str:
                return json.dumps(_audit_payload())

        self.brain.train(epochs=4, seed=9, limit=40)
        result = self.brain.evolve(
            generations=2,
            population=5,
            structural=True,
            architecture=True,
            epochs_per_candidate=2,
            seed=9,
            limit=40,
            llm_client=FakeClient(),
        )
        self.assertTrue(result["ok"])
        current = self.brain.store.current()
        self.assertTrue(current["architecture"]["modules"])
        self.assertTrue(
            any(audit["module"] for row in result["chain"] for audit in row["llm_audits"])
        )
        modules = current["architecture"]["modules"]
        self.assertTrue(modules)
        for module_id in modules:
            spec = MODULE_BY_ID[module_id]
            self.assertIn(spec.head_id, current["topology"]["heads"])
        system = ExpertSystem(self.settings, self.sandbox)
        self.assertGreaterEqual(len(system.experts), 6)
        self.assertGreaterEqual(len(system.oracles), 6)
        module_ids = {node["id"] for node in system.module_graph()["nodes"]}
        self.assertTrue(
            any(module_id in node_id for module_id in modules for node_id in module_ids)
        )
        self.brain.restore(GOLDEN_ID)
        system._refresh_registry()
        self.assertEqual(len(system.experts), 6)
        self.assertEqual(len(system.oracles), 5)


if __name__ == "__main__":
    unittest.main()

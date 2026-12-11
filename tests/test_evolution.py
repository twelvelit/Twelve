from __future__ import annotations

import ast
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve import evolution, primitives
from twelve.architecture import (
    ALL_HEAD_IDS,
    MODULE_BY_ID,
    evolved_module_specs,
    reset_registry,
)
from twelve.brain.features import (
    BASE_FEATURE_DIM,
    FEATURE_NAMES,
    extract_features,
)
from twelve.brain.network import Brain
from twelve.brain.service import BrainService
from twelve.config import Settings
from twelve.sandbox import Sandbox


class EvolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-evolution-", dir=runtime))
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
            enable_llm_audit=False,
        )
        self.settings.ensure_dirs()
        (self.root / "README.md").write_text(
            "twelve\nsecond line\nthird line\n", encoding="utf-8"
        )
        self.addCleanup(self._cleanup)
        self.addCleanup(reset_registry)
        self.addCleanup(primitives.reset_dynamic)
        reset_registry()
        primitives.reset_dynamic()
        self.sandbox = Sandbox(self.settings)

    def _cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------- modules
    def test_every_module_candidate_is_valid_and_auditable(self) -> None:
        for candidate in evolution.MODULE_CANDIDATES:
            spec = evolution.propose(candidate.id)
            validation = evolution.validate_module(spec)
            self.assertTrue(validation["ok"], (candidate.id, validation))
            self.assertEqual(spec.origin, "evolved")
            self.assertTrue(spec.id.startswith(("oracle_", "expert_")))
            source = evolution.materialize_source(spec)
            tree = ast.parse(source)
            imports = [
                node
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
            self.assertEqual(len(imports), 1)
            self.assertNotIn("eval(", source)
            self.assertNotIn("exec(", source)

    def test_module_promotion_persists_source_and_registers_head(self) -> None:
        spec = evolution.propose("oracle_denied_surface")
        result = evolution.promote(
            self.settings,
            spec,
            audit={"advisory": True, "useful": False},
            provenance={"source": "test"},
        )
        self.assertTrue(result["ok"])
        self.assertIn("oracle_denied_surface", MODULE_BY_ID)
        self.assertIn("oracle_denied_surface", ALL_HEAD_IDS)
        store = evolution.ModuleStore(self.settings)
        rows = store.list()
        self.assertEqual([row["id"] for row in rows], ["oracle_denied_surface"])
        source_path = Path(result["record"]["source"])
        self.assertTrue(source_path.exists())
        source = source_path.read_text(encoding="utf-8")
        self.assertIn("oracle_denied_surface", source)
        self.assertNotIn("eval(", source)
        versions = store.versions("oracle_denied_surface")
        self.assertEqual(len(versions), 1)
        self.assertTrue(versions[0]["validation"]["ok"])

    def test_module_registry_round_trip_after_reset(self) -> None:
        evolution.promote(self.settings, evolution.propose("expert_socket_recon"))
        reset_registry()
        self.assertNotIn("expert_socket_recon", MODULE_BY_ID)
        loaded = evolution.load_modules(self.settings)
        self.assertEqual([spec.id for spec in loaded], ["expert_socket_recon"])
        self.assertIn("expert_socket_recon", MODULE_BY_ID)

    def test_module_rejects_base_collision_and_bad_params(self) -> None:
        base = evolution.propose("oracle_denied_surface")
        collision = replace(base, id="oracle_cost", head_id="oracle_cost")
        validation = evolution.validate_module(collision)
        self.assertFalse(validation["ok"])
        self.assertFalse(validation["checks"]["base_collision"])

        bad_template = replace(base, template="arbitrary_code")
        self.assertFalse(evolution.validate_module(bad_template)["ok"])

        bad_params = replace(base, params={"field": "/etc/passwd", "op": ">=", "value": 1})
        self.assertFalse(evolution.validate_module(bad_params)["ok"])

        bad_rule = replace(base, label_rule={"feature": "not_a_real_feature", "op": ">=", "value": 1})
        self.assertFalse(evolution.validate_module(bad_rule)["ok"])

        expert = evolution.propose("expert_socket_recon")
        mutating = replace(
            expert,
            params={**expert.params, "action": "write"},
        )
        self.assertFalse(evolution.validate_module(mutating)["ok"])

    def test_build_module_entry_point_and_rejection(self) -> None:
        spec = evolution.build_module(
            module_id="oracle_owned_paths",
            kind="oracle",
            label="Owned paths",
            domain="ownership",
            description="Flags targets on project-owned absolute paths rather than foreign trees.",
            template="path_class",
            params={"prefixes": [str(self.root)]},
            label_rule={"feature": "path:project", "op": ">=", "value": 1.0},
        )
        self.assertEqual(spec.origin, "evolved")
        self.assertTrue(evolution.validate_module(spec)["ok"])
        evolution.promote(self.settings, spec)
        self.assertIn("oracle_owned_paths", MODULE_BY_ID)
        with self.assertRaises(ValueError):
            evolution.build_module(
                module_id="oracle_bad",
                kind="oracle",
                label="Bad",
                domain="bad",
                description="short",
                template="path_class",
                params={"prefixes": ["relative/path"]},
                label_rule={"feature": "path:project", "op": ">=", "value": 1.0},
            )

    def test_promoted_module_head_can_be_added_to_a_brain(self) -> None:
        spec = evolution.propose("expert_executable_recon")
        evolution.promote(self.settings, spec)
        brain = Brain(input_dim=BASE_FEATURE_DIM, hidden=4, seed=2)
        result = brain.add_head(spec, __import__("random").Random(1))
        self.assertIsNotNone(result)
        self.assertIn(spec.head_id, brain.head_ids)

    def test_evolved_feature_fields_are_derived_from_nodes(self) -> None:
        from twelve.ai.evolved import _feature_value
        from twelve.model import Node

        large = Node(
            id="file_x",
            kind="file",
            label="big.bin",
            features={"path": "/home/twelve/12/big.bin", "size": 1_000_000},
        )
        self.assertEqual(_feature_value(large, "size:log"), 1.0)
        self.assertGreaterEqual(_feature_value(large, "path:depth"), 0.4)

        denied = Node(
            id="file_y",
            kind="file",
            label="environ",
            features={"path": "/proc/1/environ"},
        )
        self.assertEqual(_feature_value(denied, "path:denied"), 1.0)
        self.assertEqual(_feature_value(denied, "target:sensitive_name"), 1.0)

        root_owned = Node(
            id="proc_z",
            kind="process",
            label="init",
            features={"path": "/proc/1", "uid": 0},
        )
        self.assertEqual(_feature_value(root_owned, "ctx:root_uid"), 1.0)
        self.assertEqual(_feature_value(root_owned, "path:denied"), 0.0)
        # A hypothesis without a node can still be scored from its target path.
        self.assertEqual(
            _feature_value(None, "path:denied", path_fallback="/proc/1/environ"), 1.0
        )
        self.assertGreater(
            _feature_value(None, "path:depth", path_fallback="/a/b/c/d/e/f"), 0.4
        )

    def test_every_candidate_receives_supervision(self) -> None:
        from twelve.brain.dataset import build_dataset

        for candidate in evolution.MODULE_CANDIDATES:
            evolution.promote(self.settings, evolution.propose(candidate.id))
        dataset = build_dataset(
            self.settings, self.sandbox, seed=5, limit=200, include_real=False
        )
        positives = {candidate.id: 0 for candidate in evolution.MODULE_CANDIDATES}
        for sample in dataset.samples:
            for head in positives:
                if sample.labels.get(head, 0.0) >= 0.5:
                    positives[head] += 1
        for head, count in positives.items():
            self.assertGreater(count, 0, f"{head} received no positive supervision")

    def test_evolved_module_instantiates_and_receives_labels(self) -> None:
        from twelve.ai.experts import default_experts
        from twelve.ai.oracles import default_oracles
        from twelve.brain.dataset import build_dataset

        oracle_spec = evolution.propose("oracle_denied_surface")
        expert_spec = evolution.propose("expert_socket_recon")
        evolution.promote(self.settings, oracle_spec)
        evolution.promote(self.settings, expert_spec)
        oracles = default_oracles({oracle_spec.id})
        experts = default_experts({expert_spec.id})
        self.assertTrue(any(oracle.id == oracle_spec.id for oracle in oracles))
        self.assertTrue(
            any(oracle.metadata().get("origin") == "evolved" for oracle in oracles)
        )
        self.assertTrue(any(expert.id == "socket_recon" for expert in experts))
        self.assertTrue(
            any(
                (expert.metadata().get("module") or {}).get("id") == expert_spec.id
                for expert in experts
            )
        )
        dataset = build_dataset(
            self.settings, self.sandbox, seed=5, limit=24, include_real=False
        )
        self.assertTrue(dataset.samples)
        labels = dataset.samples[0].labels
        self.assertIn(oracle_spec.head_id, labels)
        self.assertIn(expert_spec.head_id, labels)

    def test_service_module_foundry_status_and_promotion(self) -> None:
        brain = BrainService(self.settings, self.sandbox)
        status = brain.evolution_status()
        self.assertTrue(status["ok"])
        self.assertEqual(
            len(status["modules"]["candidates"]), len(evolution.MODULE_CANDIDATES)
        )
        proposed = brain.propose_module("oracle_exec_surface")
        self.assertTrue(proposed["ok"])
        self.assertIn("source", proposed)
        result = brain.evolve_modules(candidates=["oracle_exec_surface"], limit=12)
        self.assertTrue(result["ok"])
        self.assertEqual(result["promoted"], ["oracle_exec_surface"])
        self.assertFalse(result["results"][0]["audit"]["available"])
        self.assertTrue(result["results"][0]["promoted"])
        self.assertIn("oracle_exec_surface", MODULE_BY_ID)

    # ---------------------------------------------------------- primitives
    def test_every_primitive_candidate_validates_and_has_safe_source(self) -> None:
        for candidate in primitives.PRIMITIVE_CANDIDATES:
            validation = primitives.validate_primitive_report(candidate)
            self.assertTrue(validation["ok"], (candidate.action, validation))
            self.assertFalse(candidate.mutating)
            source = primitives.materialize_source(candidate)
            ast.parse(source)
            self.assertNotIn("eval(", source)
            self.assertNotIn("import ", source)

    def test_primitive_promotion_appends_feature_and_runs(self) -> None:
        before = list(FEATURE_NAMES)
        before_dim = len(before)
        result = primitives.promote_primitive(
            self.settings,
            primitives.propose_primitive("peek_lines"),
            sandbox=self.sandbox,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(len(FEATURE_NAMES), before_dim + 1)
        self.assertEqual(FEATURE_NAMES[:before_dim], before)
        self.assertEqual(FEATURE_NAMES[-1], "action:peek_lines")
        self.assertIn("peek_lines", primitives.available_actions())
        from twelve.ai.base import ALLOWED_ACTIONS

        self.assertIn("peek_lines", ALLOWED_ACTIONS)
        run = self.sandbox.run("peek_lines", str(self.root / "README.md"))
        self.assertEqual(run["count"], 3)
        self.assertEqual(run["lines"][0], "twelve")

        vector = extract_features(
            "peek_lines",
            str(self.root / "README.md"),
            settings=self.settings,
            target_kind="file",
        )
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(vector[FEATURE_NAMES.index("action:peek_lines")], 1.0)
        self.assertEqual(vector[0], 0.0)

    def test_promoted_primitive_cannot_escape_the_sandbox(self) -> None:
        from twelve.sandbox import SandboxError

        primitives.promote_primitive(
            self.settings,
            primitives.propose_primitive("peek_lines"),
            sandbox=self.sandbox,
        )
        with self.assertRaises((SandboxError, ValueError)):
            self.sandbox.run("peek_lines", "/etc/passwd")
        with self.assertRaises((SandboxError, ValueError)):
            self.sandbox.run("peek_lines", "/proc/1/environ")

        primitives.promote_primitive(
            self.settings,
            primitives.propose_primitive("walk_tree"),
            sandbox=self.sandbox,
        )
        with self.assertRaises((SandboxError, ValueError)):
            self.sandbox.run("walk_tree", "/")

    def test_primitive_rejects_base_mutating_and_bad_params(self) -> None:
        base = primitives.propose_primitive("walk_tree")
        self.assertFalse(
            primitives.validate_primitive_report(replace(base, action="read"))["ok"]
        )
        self.assertFalse(
            primitives.validate_primitive_report(replace(base, mutating=True))["ok"]
        )
        self.assertFalse(
            primitives.validate_primitive_report(
                replace(base, template="shell_command")
            )["ok"]
        )
        self.assertFalse(
            primitives.validate_primitive_report(
                replace(base, params={"max_depth": 999, "max_entries": 200})
            )["ok"]
        )

    def test_primitive_store_round_trip_restores_feature_and_action(self) -> None:
        primitives.promote_primitive(
            self.settings,
            primitives.propose_primitive("walk_tree"),
            sandbox=self.sandbox,
        )
        primitives.reset_dynamic()
        self.assertNotIn("walk_tree", primitives.available_actions())
        loaded = primitives.load_primitives(self.settings)
        self.assertEqual([spec.action for spec in loaded], ["walk_tree"])
        self.assertIn("walk_tree", primitives.available_actions())
        run = self.sandbox.run("walk_tree", str(self.root))
        self.assertGreaterEqual(run["count"], 1)
        store = primitives.PrimitiveStore(self.settings)
        rows = store.list()
        self.assertEqual(rows[0]["action"], "walk_tree")
        self.assertTrue(Path(rows[0]["spec"]["action"]).name)

    def test_service_primitive_promotion_and_status(self) -> None:
        brain = BrainService(self.settings, self.sandbox)
        status = brain.evolution_status()
        self.assertEqual(
            len(status["primitives"]["candidates"]),
            len(primitives.PRIMITIVE_CANDIDATES),
        )
        proposed = brain.propose_primitive("tail_lines")
        self.assertTrue(proposed["ok"])
        self.assertTrue(proposed["probe"]["ok"])
        result = brain.evolve_primitives(candidates=["tail_lines"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["promoted"], ["tail_lines"])
        self.assertIn("tail_lines", result["available_actions"])
        self.assertEqual(result["feature_dim"], len(FEATURE_NAMES))

    def test_unknown_candidates_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evolution.propose("oracle_missing")
        with self.assertRaises(ValueError):
            primitives.propose_primitive("missing_primitive")
        with self.assertRaises(ValueError):
            evolution.promote(
                self.settings,
                replace(
                    evolution.propose("oracle_denied_surface"),
                    id="expert_wrong_kind",
                ),
            )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.bisect import (
    bisect_brain,
    bisect_graph,
    bisect_sequence,
    validate_graph_target,
)
from twelve.brain.store import GOLDEN_ID, BrainStore
from twelve.config import Settings
from twelve.model import Graph
from twelve.store import StateStore


class BisectSequenceTests(unittest.TestCase):
    def test_finds_first_true_in_monotonic_sequence(self) -> None:
        items = list(range(10))
        result = bisect_sequence(items, lambda value: value >= 6)
        self.assertEqual(result["first_index"], 6)
        self.assertEqual(result["last_false_index"], 5)
        self.assertTrue(result["monotonic"])

    def test_flags_non_monotonic_chain(self) -> None:
        items = list(range(8))
        result = bisect_sequence(items, lambda value: value in {2, 7})
        self.assertEqual(result["first_index"], 2)
        self.assertFalse(result["monotonic"])
        self.assertIn("non-monotonic", result["method"])

    def test_handles_already_true_and_never_true(self) -> None:
        always = bisect_sequence(list(range(4)), lambda _value: True)
        self.assertEqual(always["first_index"], 0)
        never = bisect_sequence(list(range(4)), lambda _value: False)
        self.assertIsNone(never["first_index"])
        self.assertEqual(never["last_false_index"], 3)

    def test_rejects_empty_sequence(self) -> None:
        with self.assertRaises(ValueError):
            bisect_sequence([], lambda _value: True)


class BisectStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-bisect-", dir=runtime))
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

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _chain(self) -> tuple[StateStore, Graph, Graph]:
        store = StateStore(self.settings)
        store.set_graph(Graph({"sensor": "test"}))
        first = Graph({"sensor": "test"})
        dir_node = first.add_node("dir", "/x", "x", {"path": "/x"})
        store.set_graph(first)
        second = Graph({"sensor": "test"})
        second.add_node("dir", "/x", "x", {"path": "/x"})
        file_node = second.add_node("file", "/x/a", "a", {"path": "/x/a"})
        second.add_edge(dir_node.id, file_node.id, "contains")
        store.set_graph(second)
        return store, first, second

    def test_graph_bisection_finds_first_version_with_node(self) -> None:
        store, _first, second = self._chain()
        file_node = next(
            node for node in second.nodes.values() if node.kind == "file"
        )
        result = bisect_graph(store, {"kind": "node", "id": file_node.id})
        self.assertTrue(result["ok"])
        self.assertEqual(result["first_true"]["version"], 3)
        self.assertEqual(result["last_false"]["version"], 2)

    def test_graph_bisection_finds_absent_node(self) -> None:
        store, _first, second = self._chain()
        file_node = next(
            node for node in second.nodes.values() if node.kind == "file"
        )
        result = bisect_graph(store, {"kind": "absent_node", "id": file_node.id})
        self.assertEqual(result["first_true"]["version"], 1)

    def test_graph_bisection_respects_version_range(self) -> None:
        store, _first, second = self._chain()
        file_node = next(
            node for node in second.nodes.values() if node.kind == "file"
        )
        result = bisect_graph(
            store,
            {"kind": "node", "id": file_node.id},
            from_version=3,
        )
        self.assertEqual(result["range"]["count"], 1)
        self.assertEqual(result["first_true"]["version"], 3)

    def test_graph_bisection_supports_delta_score_and_fields(self) -> None:
        store, _first, _second = self._chain()
        score = bisect_graph(store, {"kind": "delta_score", "value": 0.0})
        self.assertEqual(score["first_true"]["version"], 1)
        field = bisect_graph(
            store,
            {"kind": "field", "field": "kind", "op": "eq", "value": "file"},
        )
        self.assertEqual(field["first_true"]["version"], 3)
        significant = bisect_graph(store, {"kind": "significant"})
        self.assertEqual(significant["first_true"]["version"], 3)

    def test_invalid_targets_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_graph_target({"kind": "nope"})
        with self.assertRaises(ValueError):
            validate_graph_target({"kind": "node"})
        with self.assertRaises(ValueError):
            validate_graph_target({"kind": "field", "field": "kind", "op": "nope"})
        with self.assertRaises(ValueError):
            validate_graph_target({"kind": "delta_score"})

    def test_brain_bisection_uses_backup_metrics(self) -> None:
        store = BrainStore(self.settings)
        above = bisect_brain(
            store, metric="efficiency", direction="above", threshold=-1.0
        )
        self.assertEqual(above["first_true"]["id"], GOLDEN_ID)
        below = bisect_brain(
            store, metric="params", direction="below", threshold=1.0
        )
        self.assertIsNone(below["first_true"])
        with self.assertRaises(ValueError):
            bisect_brain(store, metric="nope", direction="above", threshold=0.0)
        with self.assertRaises(ValueError):
            bisect_brain(
                store,
                metric="efficiency",
                direction="above",
                threshold=-1.0,
                since="missing",
            )


if __name__ == "__main__":
    unittest.main()

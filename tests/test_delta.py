from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.brain.dataset import _delta_samples
from twelve.brain.features import FEATURE_NAMES, extract_delta_features
from twelve.config import Settings
from twelve.delta import compare_graphs, delta_feature_values
from twelve.model import Graph
from twelve.store import StateStore


def _graph(mode: int = 0o644, size: int = 10, label: str = "note.txt") -> Graph:
    graph = Graph({"sensor": "test"})
    file_node = graph.add_node(
        "file",
        "/tmp/note.txt",
        label,
        {"path": "/tmp/note.txt", "mode": mode, "size": size, "uid": 1000, "last_seen": 1.0},
    )
    dir_node = graph.add_node("dir", "/tmp", "tmp", {"path": "/tmp"})
    graph.add_edge(dir_node.id, file_node.id, "contains")
    return graph


class DeltaTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-delta-", dir=runtime))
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

    def test_compare_detects_added_removed_and_changed(self) -> None:
        before = _graph()
        after = _graph(mode=0o4755, size=12, label="renamed.txt")
        after.add_node("process", "/proc/42", "worker", {"pid": 42})
        node_id = next(iter(before.nodes))
        removed = before.add_node("file", "/tmp/gone.txt", "gone", {"path": "/tmp/gone.txt"})
        after.nodes.pop(removed.id, None)

        delta = compare_graphs(before, after, from_snapshot="s1", to_snapshot="s2")

        self.assertFalse(delta["initial"])
        self.assertEqual(delta["counts"]["added_nodes"], 1)
        self.assertEqual(delta["counts"]["removed_nodes"], 1)
        self.assertEqual(delta["counts"]["changed_nodes"], 1)
        self.assertTrue(delta["significant"])
        self.assertGreater(delta["score"], 0.0)
        self.assertEqual(delta["by_kind"]["added"].get("process"), 1)
        self.assertIn("security", delta["change_classes"])
        self.assertIn("content", delta["change_classes"])
        changed = delta["changed_nodes"][0]
        fields = {row["field"] for row in changed["changes"]}
        self.assertIn("mode", fields)
        self.assertIn("size", fields)
        self.assertNotIn("last_seen", fields)
        self.assertEqual(delta["id"].startswith("delta_"), True)
        self.assertLessEqual(len(delta["highlights"]), 16)

    def test_initial_delta_is_idle(self) -> None:
        delta = compare_graphs(None, _graph(), initial=True, to_snapshot="s1")
        self.assertTrue(delta["initial"])
        self.assertFalse(delta["significant"])
        self.assertEqual(delta["score"], 0.0)
        self.assertEqual(delta["counts"]["added_nodes"], 2)

    def test_store_persists_deltas_and_summary(self) -> None:
        store = StateStore(self.settings)
        first = store.set_graph(_graph())
        first_delta = first["last_delta"]
        self.assertTrue(first_delta["initial"])
        self.assertEqual(first["delta_count"], 1)

        second = store.set_graph(_graph(mode=0o600))
        last = second["last_delta"]
        self.assertFalse(last["initial"])
        self.assertNotEqual(last["id"], first_delta["id"])
        self.assertEqual(second["metadata"]["last_delta"]["id"], last["id"])
        self.assertEqual(second["delta_count"], 2)
        self.assertEqual(first["version"], 1)
        self.assertEqual(second["version"], 2)
        self.assertEqual(last["version"], 2)
        self.assertEqual(second["metadata"]["parent_snapshot"], first["snapshot_id"])

        loaded = store.load_delta(last["id"])
        self.assertEqual(loaded["counts"]["changed_nodes"], 1)
        self.assertEqual(loaded["version"], 2)
        deltas = store.list_deltas(10)
        self.assertEqual(len(deltas), 2)
        recent = store.recent_deltas(10)
        self.assertEqual([row["id"] for row in recent], [last["id"]])
        versions = store.list_versions(10)
        self.assertEqual([row["version"] for row in versions], [1, 2])
        self.assertEqual(versions[-1]["id"], last["id"])
        self.assertEqual(store.summary()["last_delta"]["id"], last["id"])

        reopened = StateStore(self.settings)
        self.assertEqual(reopened.summary()["version"], 2)
        self.assertEqual(reopened.list_versions(10)[-1]["id"], last["id"])

    def test_delta_features_are_appended_without_moving_base(self) -> None:
        before = _graph()
        after = _graph(mode=0o777)
        after.add_node("socket", "tcp:1", "tcp", {"remote": "127.0.0.1:1"})
        delta = compare_graphs(before, after)
        values = delta_feature_values(delta)
        self.assertIn("delta:added_log", values)
        self.assertIn("delta:score", values)

        vector = extract_delta_features(delta, settings=self.settings)
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(vector[FEATURE_NAMES.index("action:observe")], 1.0)
        index = {name: position for position, name in enumerate(FEATURE_NAMES)}
        self.assertGreater(vector[index["delta:added_log"]], 0.0)
        self.assertEqual(vector[index["delta:kind_socket"]], 1.0)
        self.assertEqual(vector[index["delta:security_change"]], 1.0)
        for position in range(52):
            self.assertGreaterEqual(vector[position], 0.0)
            self.assertLessEqual(vector[position], 1.0)

    def test_delta_history_features_describe_the_chain(self) -> None:
        initial = compare_graphs(None, _graph(), initial=True, to_snapshot="s1")
        first = compare_graphs(_graph(), _graph(mode=0o600), to_snapshot="s2")
        first["version"] = 2
        second = compare_graphs(_graph(mode=0o600), _graph(mode=0o600), to_snapshot="s3")
        second["version"] = 3
        vector = extract_delta_features(
            second, settings=self.settings, history=[initial, first]
        )
        index = {name: position for position, name in enumerate(FEATURE_NAMES)}
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(vector[index["delta:hist_prev_significant"]], 1.0)
        self.assertGreater(vector[index["delta:hist_chain"]], 0.0)
        self.assertGreater(vector[index["delta:hist_significant_rate"]], 0.0)
        empty = extract_delta_features(second, settings=self.settings)
        self.assertEqual(empty[index["delta:hist_chain"]], 0.0)
        self.assertEqual(empty[index["delta:hist_prev_significant"]], 0.0)

    def test_dataset_uses_persisted_delta_as_transition_sample(self) -> None:
        store = StateStore(self.settings)
        store.set_graph(_graph())
        store.set_graph(_graph(mode=0o777))
        store.set_graph(_graph(mode=0o777))
        latest = store.load_delta(store.summary()["last_delta"]["id"])
        target = self.settings.delta_dir / f"{latest['id']}.json"
        self.assertTrue(target.exists())

        samples = _delta_samples(self.settings)
        self.assertEqual(len(samples), 2)
        sample = samples[-1]
        self.assertEqual(sample.action, "observe")
        self.assertEqual(sample.source, "graph_delta")
        self.assertEqual(sample.labels["oracle_delta_activity"], 0.0)
        self.assertEqual(sample.outcome["version"], 3)
        self.assertEqual(sample.outcome["history_depth"], 2)
        self.assertEqual(len(sample.features), len(FEATURE_NAMES))
        index = {name: position for position, name in enumerate(FEATURE_NAMES)}
        self.assertEqual(sample.features[index["delta:hist_prev_significant"]], 1.0)
        significant = samples[0]
        self.assertEqual(significant.labels["oracle_delta_activity"], 1.0)
        self.assertEqual(significant.outcome["version"], 2)
        self.assertEqual(significant.outcome["history_depth"], 1)


if __name__ == "__main__":
    unittest.main()

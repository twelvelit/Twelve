from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.ai.base import ActionSpec, AnalysisContext, Hypothesis
from twelve.ai.engine import ExpertSystem, MODEL_VERSION
from twelve.ai.oracles import ApplicabilityOracle
from twelve.config import Settings
from twelve.model import Graph
from twelve.sandbox import Sandbox


class AITests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-ai-", dir=runtime))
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
        self.graph = self._graph()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _graph(self) -> Graph:
        graph = Graph({"snapshot_id": "snap_test"})
        host = graph.add_node("host", "test-host", "test-host")
        root_user = graph.add_node("user", "0", "root", {"uid": 0})
        proc = graph.add_node(
            "process",
            "1:100",
            "systemd [1]",
            {
                "pid": 1,
                "ppid": 0,
                "comm": "systemd",
                "uid": 0,
                "gid": 0,
                "state": "S",
                "fd_count": 12,
                "seccomp": 0,
                "cmdline": ["/usr/lib/systemd/systemd"],
                "exe": "/usr/lib/systemd/systemd",
            },
        )
        suid = graph.add_node(
            "file",
            str(self.root / "suid-tool"),
            "suid-tool",
            {
                "path": str(self.root / "suid-tool"),
                "mode": "0o4755",
                "suid": True,
                "size": 1200,
            },
        )
        sensitive = graph.add_node(
            "file",
            "/etc/shadow",
            "shadow",
            {"path": "/etc/shadow", "mode": "0o640", "size": 1000},
        )
        socket_node = graph.add_node(
            "socket",
            "4242",
            "tcp 00000000:1F90",
            {"inode": 4242, "protocol": "tcp", "state": "LISTEN", "local": "00000000:1F90", "uid": 0},
        )
        mount = graph.add_node(
            "mount",
            "/|overlay|overlay",
            "/",
            {"source": "overlay", "target": "/", "fstype": "overlay", "options": ["rw", "relatime"]},
        )
        graph.add_edge(host.id, root_user.id, "has_user")
        graph.add_edge(proc.id, root_user.id, "runs_as")
        graph.add_edge(proc.id, suid.id, "has_fd", {"fd": 3})
        graph.add_edge(proc.id, socket_node.id, "has_fd", {"fd": 5})
        graph.add_edge(host.id, mount.id, "has_mount")
        graph.add_edge(mount.id, host.id, "mounted_at")
        graph._test_sensitive = sensitive  # type: ignore[attr-defined]
        graph._test_suid = suid  # type: ignore[attr-defined]
        graph._test_socket = socket_node  # type: ignore[attr-defined]
        graph._test_process = proc  # type: ignore[attr-defined]
        return graph

    def test_registry_snapshot_is_created(self) -> None:
        system = ExpertSystem(self.settings, self.sandbox)
        summary = system.summary()
        self.assertEqual(summary["model_version"], MODEL_VERSION)
        self.assertEqual(summary["status"], "ready")
        self.assertEqual(summary["experts"], 6)
        self.assertEqual(summary["oracles"], 5)
        self.assertTrue((self.root / ".twelve" / "ai" / "current.json").exists())

    def test_global_analysis_produces_consilium(self) -> None:
        system = ExpertSystem(self.settings, self.sandbox)
        snapshot = system.analyze(self.graph, goal="recon", max_hypotheses=8)
        self.assertTrue(snapshot["ok"])
        self.assertGreater(snapshot["stats"]["hypotheses"], 0)
        self.assertEqual(snapshot["graph_snapshot_id"], "snap_test")
        self.assertTrue(snapshot["hypotheses"])
        first = snapshot["hypotheses"][0]
        self.assertIn(first["verdict"], {"recommend", "inspect", "low_value", "reject"})
        self.assertIn("oracle_applicability", first["oracles"])
        self.assertIn("uncertainty", first["consilium"])
        self.assertIn(snapshot["consilium"]["verdicts"]["recommend"], range(0, 20))
        model = system.model_payload()
        self.assertEqual(model["graph_snapshot_id"], "snap_test")
        self.assertEqual(model["snapshot_id"], snapshot["snapshot_id"])

    def test_focus_on_suid_file_is_focused(self) -> None:
        system = ExpertSystem(self.settings, self.sandbox)
        suid = self.graph._test_suid  # type: ignore[attr-defined]
        snapshot = system.analyze(
            self.graph,
            focus_node_id=suid.id,
            goal="privilege",
            max_hypotheses=8,
        )
        self.assertTrue(snapshot["hypotheses"])
        targets = {item["action"]["target"] for item in snapshot["hypotheses"]}
        self.assertIn(str(self.root / "suid-tool"), targets)
        self.assertIn("suid", snapshot["hypotheses"][0]["tags"])

    def test_analysis_ids_are_deterministic(self) -> None:
        system = ExpertSystem(self.settings, self.sandbox)
        first = system.analyze(self.graph, goal="recon", max_hypotheses=6)
        second = system.analyze(self.graph, goal="recon", max_hypotheses=6)
        self.assertEqual(
            [item["id"] for item in first["hypotheses"]],
            [item["id"] for item in second["hypotheses"]],
        )

    def test_policy_oracle_rejects_outside_root(self) -> None:
        sensitive = self.graph._test_sensitive  # type: ignore[attr-defined]
        hypothesis = Hypothesis(
            id="hyp_test",
            expert_id="test",
            title="read shadow",
            summary="test",
            action=ActionSpec(action="read", target="/etc/shadow", target_node_id=sensitive.id),
            target_kind="file",
        )
        context = AnalysisContext(self.graph, sandbox=self.sandbox)
        prediction = ApplicabilityOracle().predict(hypothesis, context)
        self.assertFalse(prediction.value["allowed"])
        self.assertEqual(prediction.score, 0.0)

    def test_module_graph_contains_all_modules(self) -> None:
        system = ExpertSystem(self.settings, self.sandbox)
        model = system.model_payload()
        self.assertEqual(model["module_graph"]["stats"]["experts"], 6)
        self.assertEqual(model["module_graph"]["stats"]["oracles"], 5)
        kinds = {node["kind"] for node in model["module_graph"]["nodes"]}
        self.assertEqual(kinds, {"router", "consilium", "expert", "oracle"})


if __name__ == "__main__":
    unittest.main()

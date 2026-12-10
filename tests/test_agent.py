from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.actions import ActionExecutor
from twelve.agent import AgentWorkflow
from twelve.ai.engine import ExpertSystem
from twelve.builder import GraphBuilder
from twelve.config import Settings
from twelve.sandbox import Sandbox
from twelve.store import StateStore


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-agent-", dir=runtime))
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
            allowed_roots=(self.root, Path("/proc")),
            fs_roots=(self.root,),
        )
        self.settings.ensure_dirs()
        (self.root / "README.md").write_text("twelve agent test\n", encoding="utf-8")
        self.sandbox = Sandbox(self.settings)
        self.actions = ActionExecutor(self.settings, self.sandbox)
        self.ai = ExpertSystem(self.settings, self.sandbox)
        self.store = StateStore(self.settings)
        self.builder = GraphBuilder(self.settings)
        self.agent = AgentWorkflow(
            self.settings,
            self.sandbox,
            self.actions,
            self.ai,
            self.store,
            self.builder,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_agent_runs_bounded_steps_and_writes_report(self) -> None:
        result = self.agent.run(goal="recon", max_steps=2, rescan=True)
        self.assertTrue(result["ok"])
        self.assertLessEqual(len(result["steps"]), 2)
        self.assertGreaterEqual(result["executed"], 1)
        self.assertIsNotNone(result["report_path"])
        report_path = Path(result["report_path"])
        self.assertTrue(report_path.exists())
        text = report_path.read_text(encoding="utf-8")
        self.assertIn("# Twelve agent report", text)
        self.assertIn("## Boundary", text)
        # Every executed step went through the same policy and action log.
        self.assertTrue(self.actions.recent(5))

    def test_agent_rejects_unknown_goal(self) -> None:
        with self.assertRaises(ValueError):
            self.agent.run(goal="nope")


if __name__ == "__main__":
    unittest.main()

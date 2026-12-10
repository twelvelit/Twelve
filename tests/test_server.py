from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.config import Settings
from twelve.server import TwelveApp


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-app-", dir=runtime))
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
        self.app = TwelveApp(self.settings)
        (self.root / "hello.txt").write_text("hello", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_scan_graph_and_action(self) -> None:
        status = self.app.scan(
            {
                "include_proc": False,
                "include_fs": True,
                "roots": [str(self.root)],
            }
        )
        self.assertTrue(status["ok"])
        self.assertGreaterEqual(status["graph"]["stats"]["nodes"], 2)
        graph = self.app.graph()
        node_ids = [node["id"] for node in graph["nodes"]]
        self.assertTrue(node_ids)
        node = self.app.node(node_ids[0])
        self.assertTrue(node["ok"])
        detail = self.app.node(node_ids[0])
        self.assertIn("neighbors", detail)

        result = self.app.action(
            {
                "action": "stat",
                "target": str(self.root / "hello.txt"),
            }
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["size"], 5)

        snapshot = self.app.snapshot()
        self.assertTrue(snapshot["ok"])
        self.assertTrue(self.app.snapshots())


if __name__ == "__main__":
    unittest.main()

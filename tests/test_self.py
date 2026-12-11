from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.config import Settings
from twelve.self_model import SelfModel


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


class SelfModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="twelve-self-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.settings = make_settings(self.root)
        self.settings.ensure_dirs()

    def test_default_identity_has_goals_and_boundaries(self) -> None:
        model = SelfModel(self.settings)
        status = model.status()
        self.assertEqual(status["name"], "Twelve")
        self.assertTrue(status["goals"])
        self.assertTrue(status["boundaries"])
        context = model.context_text()
        self.assertIn("Я — Twelve", context)
        self.assertIn("границы", context)

    def test_reflect_summarizes_real_evidence_and_persists(self) -> None:
        model = SelfModel(self.settings)
        result = model.reflect(
            {
                "brain": {
                    "efficiency": 0.9,
                    "blind_accuracy": 1.0,
                    "heads": ["a", "b", "c"],
                },
                "graph": {"nodes": 10, "edges": 9},
                "actions": [{"action": "stat", "target": "/proc/self/status"}],
                "language": {"turns": 4, "chars": 40},
                "workspace": [{"path": "notes.txt", "size": 12}],
                "quarantine": [],
            }
        )
        narrative = result["narrative"]
        self.assertIn("3 голов", narrative)
        self.assertIn("10 узлов", narrative)
        self.assertIn("stat", narrative)
        self.assertIn("песочниц", narrative)
        self.assertEqual(model.status()["reflections"], 1)

        restored = SelfModel(self.settings)
        self.assertEqual(restored.status()["reflections"], 1)
        self.assertEqual(restored.status()["last_reflection"], narrative)

    def test_observe_turn_updates_counters(self) -> None:
        model = SelfModel(self.settings)
        model.observe_turn("привет", "привет", teacher=False, unknown=False)
        model.observe_turn("Ω", "не знаю", teacher=True, unknown=True)
        status = model.status()
        self.assertEqual(status["turns"], 2)
        self.assertEqual(status["competence"]["teacher_turns"], 1)
        self.assertEqual(status["competence"]["unknown_turns"], 1)
        self.assertTrue(status["last_teacher"])

    def test_reflection_history_is_bounded(self) -> None:
        model = SelfModel(self.settings)
        for _ in range(30):
            model.reflect({"graph": {"nodes": 1, "edges": 0}})
        self.assertLessEqual(len(model.status()["history"]), 8)
        self.assertEqual(model.status()["reflections"], 30)


if __name__ == "__main__":
    unittest.main()

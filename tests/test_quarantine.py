from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from twelve.brain.service import BrainService
from twelve.brain.store import GOLDEN_ID, QUARANTINE_CATEGORIES
from twelve.config import Settings
from twelve.sandbox import Sandbox


class QuarantineTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-quarantine-", dir=runtime))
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
        self.sandbox = Sandbox(self.settings)
        self.brain = BrainService(self.settings, self.sandbox)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _line(self, label: str = "bad line") -> str:
        payload = self.brain.create_backup(label)["backup"]
        return payload["id"]

    def test_quarantine_forks_line_and_rolls_back(self) -> None:
        line_id = self._line()
        result = self.brain.quarantine(
            line_id,
            reason="blind protocol regression",
            category="bad_mutation",
            source="unit test",
            restore_to=GOLDEN_ID,
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["rolled_back"])
        self.assertEqual(result["current_id"], GOLDEN_ID)
        row = result["quarantine"]
        self.assertEqual(row["backup_id"], line_id)
        self.assertEqual(row["status"], "rolled_back")
        self.assertEqual(row["restored_to"], GOLDEN_ID)
        self.assertEqual(row["category"], "bad_mutation")
        self.assertEqual(row["negative_example"]["avoid"], "bad_mutation")
        self.assertIn("blind protocol regression", row["negative_example"]["reason"])

        listed = self.brain.list_quarantine()
        self.assertEqual(len(listed["quarantine"]), 1)
        self.assertNotIn("payload", listed["quarantine"][0])
        self.assertEqual(len(listed["negative_examples"]), 1)

        full = self.brain.store.get_quarantine(row["id"])
        self.assertEqual(full["payload"]["id"], line_id)
        self.assertTrue(full["payload"].get("weights"))

        events = self.brain.store.events(20)
        self.assertIn("quarantine", {event["type"] for event in events})
        backups = {item["id"]: item for item in self.brain.store.list_backups()}
        self.assertTrue(backups[line_id]["quarantined"])

    def test_golden_base_cannot_be_quarantined(self) -> None:
        with self.assertRaises(ValueError):
            self.brain.quarantine(GOLDEN_ID, reason="nope", category="manual")

    def test_unknown_category_is_rejected(self) -> None:
        line_id = self._line()
        with self.assertRaises(ValueError):
            self.brain.quarantine(line_id, reason="nope", category="made_up")
        self.assertIn("manual", QUARANTINE_CATEGORIES)

    def test_duplicate_quarantine_is_idempotent(self) -> None:
        line_id = self._line()
        first = self.brain.quarantine(line_id, reason="first", category="manual")
        second = self.brain.quarantine(line_id, reason="second", category="manual")
        self.assertEqual(first["quarantine"]["id"], second["quarantine"]["id"])
        self.assertEqual(len(self.brain.list_quarantine()["quarantine"]), 1)

        rolled = self.brain.quarantine(
            line_id, reason="rollback now", category="manual", restore_to=GOLDEN_ID
        )
        self.assertEqual(rolled["quarantine"]["id"], first["quarantine"]["id"])
        self.assertEqual(rolled["quarantine"]["status"], "rolled_back")
        self.assertEqual(rolled["current_id"], GOLDEN_ID)

    def test_quarantined_backup_survives_rotation(self) -> None:
        line_id = self._line("old rejected line")
        self.brain.quarantine(line_id, reason="keep me", category="bad_mutation")
        for index in range(85):
            self.brain.store.create_manual(f"rotation {index}")
        path = self.brain.store.backups_dir / f"{line_id}.json"
        self.assertTrue(path.exists())
        backups = {item["id"]: item for item in self.brain.store.list_backups()}
        self.assertIn(line_id, backups)
        self.assertEqual(len(self.brain.list_quarantine()["quarantine"]), 1)

    def test_immune_dry_run_then_quarantine_and_rollback(self) -> None:
        line_id = self._line()
        fake_audit = {
            "ok": True,
            "verdict": "fail",
            "criteria": {
                "blind_not_below_golden": False,
                "applicability": True,
                "calibration": True,
                "not_below_random": True,
            },
            "current": {"efficiency": 0.2},
            "golden": {"efficiency": 0.8},
            "blind_samples": 16,
            "quarantine": None,
        }
        with mock.patch.object(self.brain, "audit", return_value=fake_audit):
            dry = self.brain.immune(dry_run=True)
            self.assertEqual(dry["action"], "would_quarantine")
            self.assertEqual(dry["category"], "bad_mutation")
            self.assertEqual(self.brain.store.current()["id"], line_id)
            self.assertEqual(self.brain.list_quarantine()["quarantine"], [])

            result = self.brain.immune()
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(result["action"], "quarantined_and_rolled_back")
        self.assertEqual(result["category"], "bad_mutation")
        self.assertEqual(result["current_id"], GOLDEN_ID)
        self.assertEqual(result["quarantine"]["backup_id"], line_id)
        self.assertEqual(result["quarantine"]["restored_to"], GOLDEN_ID)

    def test_immune_status_reports_tiers_and_quarantine(self) -> None:
        line_id = self._line()
        self.brain.quarantine(line_id, reason="bad line", category="bad_mutation")
        status = self.brain.immune_status()
        self.assertTrue(status["ok"])
        self.assertEqual(set(status["tiers"]), {"oracle", "blind", "llm"})
        self.assertEqual(status["stable_point"], GOLDEN_ID)
        self.assertEqual(status["quarantine"]["count"], 1)
        self.assertEqual(status["quarantine"]["active"], 1)
        self.assertEqual(status["quarantine"]["latest"]["backup_id"], line_id)
        self.assertEqual(len(status["quarantine"]["negative_examples"]), 1)

    def test_immune_rolls_back_to_last_good_line(self) -> None:
        self.brain.store.update_metrics(
            GOLDEN_ID,
            {"trained": False, "blind_accuracy": 0.9, "efficiency": 0.9},
        )
        good_id = self._line("good line")
        self.brain.store.update_metrics(
            good_id,
            {"trained": True, "blind_accuracy": 0.9, "efficiency": 0.9},
        )
        bad_id = self._line("bad line")
        self.brain.store.update_metrics(
            bad_id,
            {"trained": True, "blind_accuracy": 0.5, "efficiency": 0.5},
        )
        fake_audit = {
            "ok": True,
            "verdict": "fail",
            "criteria": {
                "blind_not_below_golden": False,
                "applicability": True,
                "calibration": True,
                "not_below_random": True,
            },
            "current": {"blind_accuracy": 0.5, "efficiency": 0.5},
            "golden": {"blind_accuracy": 0.9, "efficiency": 0.9},
            "blind_samples": 16,
            "quarantine": None,
        }
        with mock.patch.object(self.brain, "audit", return_value=fake_audit):
            result = self.brain.immune()
        self.assertEqual(result["action"], "quarantined_and_rolled_back")
        self.assertEqual(result["category"], "bad_mutation")
        self.assertEqual(result["restore_to"], good_id)
        self.assertEqual(result["current_id"], good_id)
        self.assertEqual(result["bisection"]["last_false"]["id"], good_id)
        self.assertEqual(result["quarantine"]["restored_to"], good_id)
        self.assertEqual(self.brain.store.current()["id"], good_id)
        stored = self.brain.store.get_quarantine(result["quarantine"]["id"])
        self.assertEqual(stored["bisection"]["metric"], "blind_accuracy")
        self.assertEqual(stored["payload"]["id"], bad_id)

    def test_immune_classifies_bad_cluster_direction(self) -> None:
        self.brain.store.update_metrics(
            GOLDEN_ID,
            {"trained": False, "blind_accuracy": 0.9, "efficiency": 0.9},
        )
        good_id = self._line("good line")
        self.brain.store.update_metrics(
            good_id,
            {"trained": True, "blind_accuracy": 0.9, "efficiency": 0.9},
        )
        first_bad = self._line("first bad")
        self.brain.store.update_metrics(
            first_bad,
            {"trained": True, "blind_accuracy": 0.5, "efficiency": 0.5},
        )
        tip_bad = self._line("tip bad")
        self.brain.store.update_metrics(
            tip_bad,
            {"trained": True, "blind_accuracy": 0.4, "efficiency": 0.4},
        )
        fake_audit = {
            "ok": True,
            "verdict": "fail",
            "criteria": {
                "blind_not_below_golden": False,
                "applicability": True,
                "calibration": True,
                "not_below_random": True,
            },
            "current": {"blind_accuracy": 0.4, "efficiency": 0.4},
            "golden": {"blind_accuracy": 0.9, "efficiency": 0.9},
            "blind_samples": 16,
            "quarantine": None,
        }
        with mock.patch.object(self.brain, "audit", return_value=fake_audit):
            result = self.brain.immune()
        self.assertEqual(result["category"], "bad_direction")
        self.assertEqual(result["bisection"]["first_true"]["id"], first_bad)
        self.assertEqual(result["restore_to"], good_id)
        self.assertEqual(result["current_id"], good_id)

    def test_immune_passes_without_mutation(self) -> None:
        fake_audit = {
            "ok": True,
            "verdict": "pass",
            "criteria": {"blind_not_below_golden": True},
            "current": {},
            "golden": {},
            "blind_samples": 16,
            "quarantine": None,
        }
        with mock.patch.object(self.brain, "audit", return_value=fake_audit):
            result = self.brain.immune()
        self.assertEqual(result["action"], "none")
        self.assertEqual(result["verdict"], "pass")
        self.assertIsNone(result["quarantine"])
        self.assertEqual(self.brain.store.current()["id"], GOLDEN_ID)


if __name__ == "__main__":
    unittest.main()

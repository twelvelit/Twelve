from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.config import Settings
from twelve.language import (
    SEED_DIALOGUE,
    CharLanguageModel,
    ChatService,
    DialogueStore,
)
from twelve.self_model import SelfModel


class FakeTeacher:
    def __init__(self, answer: str = "внешний ответ") -> None:
        self.answer_text = answer
        self.calls: list[str] = []

    def answer(self, message: str, self_context: str = "") -> str:
        self.calls.append(message)
        return self.answer_text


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
        language_warmup_epochs=2,
        language_hidden=12,
        language_buckets=24,
        language_topic_dim=12,
        language_lr=0.06,
        language_confidence=0.05,
        language_max_reply=80,
    )


class LanguageModelTests(unittest.TestCase):
    def test_model_learns_a_character_pair(self) -> None:
        model = CharLanguageModel(buckets=32, hidden=16, topic_dim=16, lr=0.06)
        pair = [("привет", "привет друг")]
        first = model.train_pairs(pair, epochs=1)
        loss = model.train_pairs(pair, epochs=60)
        self.assertLess(loss, first)
        self.assertLess(loss, 1.0)
        reply, meta = model.generate("привет", seed=3, temperature=0.4)
        self.assertIn("привет", reply)
        self.assertGreater(meta["confidence"], 0.5)

    def test_serialization_round_trip_is_deterministic(self) -> None:
        model = CharLanguageModel(buckets=32, hidden=12, topic_dim=12, lr=0.06)
        model.train_pairs([("кто ты", "я двенадцать")], epochs=40)
        root = Path(tempfile.mkdtemp(prefix="twelve-lang-"))
        self.addCleanup(shutil.rmtree, root, True)
        path = root / "model.json"
        model.save(path)
        restored = CharLanguageModel.load(path)
        self.assertEqual(restored.status()["chars"], model.status()["chars"])
        before, _ = model.generate("кто ты", seed=9, temperature=0.4)
        after, _ = restored.generate("кто ты", seed=9, temperature=0.4)
        self.assertEqual(before, after)

    def test_understanding_tracks_unseen_characters(self) -> None:
        model = CharLanguageModel(buckets=16, hidden=8, topic_dim=8)
        model.ensure("привет")
        self.assertEqual(model.understanding("привет"), 1.0)
        self.assertLess(model.understanding("ΩΩΩ"), 0.5)


class DialogueStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="twelve-dialogue-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.settings = make_settings(self.root)
        self.settings.ensure_dirs()
        self.store = DialogueStore(self.settings)

    def test_only_vetted_replies_are_training_pairs(self) -> None:
        seed_count = len(SEED_DIALOGUE)
        self.assertEqual(len(self.store.pairs()), seed_count)
        self.store.append("вопрос", "сам придумал", source="bot", accepted=False)
        self.assertEqual(len(self.store.pairs()), seed_count)
        self.store.append("вопрос2", "учитель сказал", source="teacher", accepted=False)
        self.assertEqual(len(self.store.pairs()), seed_count + 1)
        self.store.append("вопрос3", "человек принял", source="bot", accepted=True)
        self.assertEqual(len(self.store.pairs()), seed_count + 2)

    def test_accept_last_marks_and_returns_the_turn(self) -> None:
        self.store.append("вопрос", "ответ", source="bot", accepted=False)
        entry = self.store.accept_last()
        self.assertIsNotNone(entry)
        self.assertTrue(entry["accepted"])
        self.assertIsNone(self.store.accept_last())


class ChatServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="twelve-chat-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.settings = make_settings(self.root)
        self.settings.ensure_dirs()
        self.self_model = SelfModel(self.settings)

    def test_chat_trains_on_human_text_and_persists(self) -> None:
        service = ChatService(self.settings, self_model=self.self_model, lazy=False)
        self.assertTrue((self.settings.language_dir / "model.json").exists())
        result = service.chat("привет", seed=1)
        self.assertTrue(result["ok"])
        self.assertTrue(result["reply"].strip())
        self.assertTrue(result["trained"])
        self.assertGreater(result["language"]["trained_chars"], 0)
        self.assertGreaterEqual(service.store.turn_count(), 1)
        self.assertGreaterEqual(self.self_model.status()["turns"], 1)

    def test_unaccepted_self_reply_is_not_a_training_pair(self) -> None:
        service = ChatService(
            self.settings,
            self_model=self.self_model,
            teacher=None,
            lazy=False,
        )
        service.chat("привет", seed=1)
        seed_count = len(SEED_DIALOGUE)
        self.assertEqual(len(service.store.pairs()), seed_count)
        accepted = service.accept_last()
        self.assertTrue(accepted["ok"])
        self.assertEqual(len(service.store.pairs()), seed_count + 1)

    def test_teacher_fallback_is_external_and_recorded(self) -> None:
        model = CharLanguageModel(buckets=16, hidden=8, topic_dim=8)
        model.ensure("привет")
        teacher = FakeTeacher("я не знаю, но учусь")
        service = ChatService(
            self.settings,
            self_model=self.self_model,
            teacher=teacher,
            model=model,
            lazy=False,
        )
        result = service.chat("ΩΩΩ", seed=1)
        self.assertTrue(result["teacher_used"])
        self.assertEqual(result["reply"], teacher.answer_text)
        self.assertFalse(result["unknown"])
        entries = service.store.history(5)
        self.assertEqual(entries[-1]["source"], "teacher")
        self.assertIn(("ΩΩΩ", teacher.answer_text), service.store.pairs())


if __name__ == "__main__":
    unittest.main()

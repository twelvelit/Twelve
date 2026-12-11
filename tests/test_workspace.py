from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve import primitives
from twelve.architecture import reset_registry
from twelve.config import Settings
from twelve.sandbox import Sandbox, SandboxError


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


class WorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="twelve-workspace-"))
        self.settings = make_settings(self.root)
        self.settings.ensure_dirs()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(primitives.reset_dynamic)
        self.addCleanup(reset_registry)
        self.sandbox = Sandbox(self.settings)

    def test_workspace_write_and_read(self) -> None:
        result = self.sandbox.workspace_write("notes/hello.txt", "hello\n")
        path = Path(result["path"])
        self.assertTrue(path.exists())
        self.assertEqual(path.read_text(encoding="utf-8"), "hello\n")
        listing = self.sandbox.workspace_list("notes")
        self.assertEqual(listing["count"], 1)
        self.assertEqual(self.sandbox.workspace_files()[0]["path"], "notes/hello.txt")

    def test_workspace_append(self) -> None:
        self.sandbox.workspace_write("log.txt", "one\n")
        self.sandbox.workspace_write("log.txt", "two\n", append=True)
        path = self.sandbox.workspace_root / "log.txt"
        self.assertEqual(path.read_text(encoding="utf-8"), "one\ntwo\n")

    def test_workspace_escape_is_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sandbox.workspace_write("../escape.txt", "x")
        with self.assertRaises(SandboxError):
            self.sandbox.workspace_write("/etc/passwd", "x")
        with self.assertRaises(SandboxError):
            self.sandbox.workspace_path("../../outside")

    def test_workspace_symlink_escape_is_rejected(self) -> None:
        link = self.sandbox.workspace_root / "link"
        try:
            os.symlink("/etc", link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        with self.assertRaises(SandboxError):
            self.sandbox.workspace_write("link/passwd", "x")

    def test_status_exposes_the_isolated_root(self) -> None:
        status = self.sandbox.status().to_dict()
        self.assertEqual(status["workspace_root"], str(self.sandbox.workspace_root))
        self.assertTrue(Path(status["workspace_root"]).is_dir())

    def test_base_write_to_scratch_still_works(self) -> None:
        path = self.settings.sandbox_work / "scratch.txt"
        self.sandbox.write_text(path, {"content": "scratch\n"})
        self.assertTrue(path.exists())

    def test_replaced_runtime_relocates_new_directories(self) -> None:
        temp = self.root / "other-runtime"
        settings = replace(Settings(), runtime_dir=temp)
        self.assertEqual(settings.workspace_dir, temp / "workspace")
        self.assertEqual(settings.chat_dir, temp / "chat")
        self.assertEqual(settings.self_dir, temp / "self")
        self.assertEqual(settings.language_dir, temp / "language")
        self.assertEqual(settings.neural_dir, temp / "neural")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from twelve.config import Settings
from twelve.sandbox import Sandbox, SandboxError


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-sandbox-", dir=runtime))
        base = Settings()
        self.settings = replace(
            base,
            project_root=self.root,
            runtime_dir=self.root / ".twelve",
            snapshot_dir=self.root / ".twelve" / "snapshots",
            log_dir=self.root / ".twelve" / "logs",
            sandbox_work=self.root / ".twelve" / "sandbox" / "work",
            allowed_roots=(self.root,),
            fs_roots=(self.root,),
        )
        self.settings.ensure_dirs()
        self.sandbox = Sandbox(self.settings)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_read_inside_allowed_root(self) -> None:
        path = self.root / "hello.txt"
        path.write_text("hello", encoding="utf-8")
        result = self.sandbox.read_text(path)
        self.assertEqual(result["text"], "hello")
        self.assertFalse(result["truncated"])

    def test_read_outside_allowed_root_is_denied(self) -> None:
        with self.assertRaises(SandboxError):
            self.sandbox.read_text("/etc/passwd")

    def test_symlink_escape_is_denied(self) -> None:
        link = self.root / "escape"
        link.symlink_to("/etc/passwd")
        with self.assertRaises(SandboxError):
            self.sandbox.read_text(link)

    def test_write_is_limited_to_scratch(self) -> None:
        with self.assertRaises(SandboxError):
            self.sandbox.resolve_write(self.root / "nope.txt")
        allowed = self.sandbox.resolve_write(self.settings.sandbox_work / "ok.txt")
        self.assertTrue(str(allowed).endswith("ok.txt"))

    def test_read_truncation(self) -> None:
        path = self.root / "big.txt"
        path.write_text("abcdef", encoding="utf-8")
        self.settings.max_read_bytes = 3
        result = self.sandbox.read_text(path)
        self.assertEqual(result["text"], "abc")
        self.assertTrue(result["truncated"])

    def test_list_dir(self) -> None:
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        (self.root / "sub").mkdir()
        result = self.sandbox.list_dir(self.root)
        names = {entry["name"] for entry in result["entries"]}
        self.assertIn("a.txt", names)
        self.assertIn("sub", names)

    def test_exec_is_allow_listed(self) -> None:
        with self.assertRaises(SandboxError):
            self.sandbox.exec_command("rm -rf /")

    @unittest.skipUnless(shutil.which("bwrap"), "bwrap is not installed")
    def test_exec_runs_in_bwrap(self) -> None:
        result = self.sandbox.exec_command("uname -a")
        self.assertEqual(result["returncode"], 0, result)
        self.assertIn("Linux", result["stdout"])


if __name__ == "__main__":
    unittest.main()

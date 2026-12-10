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
            delta_dir=self.root / ".twelve" / "deltas",
            log_dir=self.root / ".twelve" / "logs",
            sandbox_work=self.root / ".twelve" / "sandbox" / "work",
            brain_dir=self.root / ".twelve" / "brain",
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

    def test_write_creates_and_appends_in_scratch(self) -> None:
        path = self.settings.sandbox_work / "notes.txt"
        result = self.sandbox.write_text(path, {"content": "one\n"})
        self.assertTrue(result["created"])
        self.assertEqual(result["bytes"], 4)
        result = self.sandbox.write_text(path, {"content": "two\n", "append": True})
        self.assertFalse(result["created"])
        self.assertEqual(path.read_text(encoding="utf-8"), "one\ntwo\n")

    def test_write_relative_target_resolves_under_scratch(self) -> None:
        result = self.sandbox.write_text("relative.txt", {"content": "rel\n"})
        self.assertTrue(result["path"].startswith(str(self.settings.sandbox_work)))
        self.assertTrue((self.settings.sandbox_work / "relative.txt").exists())

    def test_write_is_size_limited(self) -> None:
        self.settings.max_write_bytes = 3
        path = self.settings.sandbox_work / "big.txt"
        with self.assertRaises(SandboxError):
            self.sandbox.write_text(path, {"content": "four"})
        allowed, reason = self.sandbox.policy_check("write", str(path), {"content": "four"})
        self.assertFalse(allowed, reason)

    def test_write_policy_rejects_outside_and_bad_parent(self) -> None:
        allowed, _ = self.sandbox.policy_check("write", str(self.root / "escape.txt"), {})
        self.assertFalse(allowed)
        allowed, reason = self.sandbox.policy_check(
            "write",
            str(self.settings.sandbox_work / "missing" / "file.txt"),
            {},
        )
        self.assertTrue(allowed, reason)
        with self.assertRaises(SandboxError):
            self.sandbox.write_text(
                self.settings.sandbox_work / "missing" / "file.txt", {"content": "x"}
            )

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

    def test_hash_file_is_sha256_and_bounded(self) -> None:
        path = self.root / "hash.txt"
        path.write_text("twelve\n", encoding="utf-8")
        result = self.sandbox.hash_file(path)
        self.assertEqual(result["algorithm"], "sha256")
        self.assertEqual(len(result["sha256"]), 64)
        self.assertEqual(result["bytes"], 7)
        with self.assertRaises(SandboxError):
            self.sandbox.hash_file(self.root / "missing.txt")
        with self.assertRaises(SandboxError):
            self.sandbox.hash_file("/etc/passwd")

    def test_search_is_literal_read_only_and_policy_gated(self) -> None:
        (self.root / "a.txt").write_text("hello TWELVE\nbye\n", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.txt").write_text("twelve nested\n", encoding="utf-8")
        result = self.sandbox.search_text(
            self.root, {"pattern": "twelve", "ignore_case": True}
        )
        self.assertGreaterEqual(result["count"], 2)
        paths = {match["path"] for match in result["matches"]}
        self.assertIn(str(self.root / "a.txt"), paths)
        self.assertIn(str(self.root / "sub" / "b.txt"), paths)
        allowed, _ = self.sandbox.policy_check(
            "search", str(self.root), {"pattern": "twelve"}
        )
        self.assertTrue(allowed)
        allowed, reason = self.sandbox.policy_check("search", str(self.root), {})
        self.assertFalse(allowed, reason)
        with self.assertRaises(SandboxError):
            self.sandbox.search_text("/etc", {"pattern": "root"})

    def test_search_skips_symlink_escape(self) -> None:
        (self.root / "inside.txt").write_text("safe marker\n", encoding="utf-8")
        (self.root / "escape").symlink_to("/etc/passwd")
        result = self.sandbox.search_text(self.root, {"pattern": "root"})
        self.assertTrue(all(match["path"] != "/etc/passwd" for match in result["matches"]))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from twelve.sensors import (
    FsSensor,
    ProcSensor,
    parse_cmdline,
    parse_mounts,
    parse_net_tcp_line,
    parse_net_unix_line,
    parse_proc_stat,
    parse_status,
    redact_argv,
)


STAT_FIELDS = [
    "S", "1", "123", "123", "0", "-1", "4194304", "100", "0", "0", "0",
    "1", "2", "0", "0", "20", "0", "3", "0", "12345", "4096", "100",
]


def fake_stat(pid: int = 123, comm: str = "bash") -> str:
    return f"{pid} ({comm}) " + " ".join(STAT_FIELDS)


STATUS = """Name:\tbash
State:\tS (sleeping)
Uid:\t1000\t1000\t1000\t1000
Gid:\t1000\t1000\t1000\t1000
Threads:\t3
VmRSS:\t2048 kB
CapEff:\t0000000000000000
Seccomp:\t2
NoNewPrivs:\t1
"""


class ParserTests(unittest.TestCase):
    def test_parse_proc_stat(self) -> None:
        parsed = parse_proc_stat(fake_stat())
        self.assertEqual(parsed["pid"], 123)
        self.assertEqual(parsed["comm"], "bash")
        self.assertEqual(parsed["state"], "S")
        self.assertEqual(parsed["ppid"], 1)
        self.assertEqual(parsed["num_threads"], 3)
        self.assertEqual(parsed["starttime"], 12345)

    def test_parse_status(self) -> None:
        parsed = parse_status(STATUS)
        self.assertEqual(parsed["name"], "bash")
        self.assertEqual(parsed["uid"], 1000)
        self.assertEqual(parsed["gid"], 1000)
        self.assertEqual(parsed["threads"], 3)
        self.assertEqual(parsed["vm_rss_kb"], 2048)
        self.assertEqual(parsed["seccomp"], "2")

    def test_cmdline_and_redaction(self) -> None:
        argv = parse_cmdline(b"bash\x00-c\x00echo hi\x00")
        self.assertEqual(argv, ["bash", "-c", "echo hi"])
        redacted = redact_argv(["tool", "--token", "abc", "--key=xyz", "--safe=1"])
        self.assertEqual(redacted, ["tool", "--token", "***", "--key=***", "--safe=1"])

    def test_parse_mounts(self) -> None:
        mounts = parse_mounts(
            "proc /proc proc rw,nosuid,nodev,noexec,relatime 0 0\n"
            "/dev/sda1 / ext4 rw,relatime 0 0\n"
        )
        self.assertEqual(len(mounts), 2)
        self.assertEqual(mounts[0]["source"], "proc")
        self.assertEqual(mounts[1]["target"], "/")
        self.assertEqual(mounts[1]["fstype"], "ext4")

    def test_parse_net_lines(self) -> None:
        tcp = parse_net_tcp_line(
            "0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 "
            "00:00000000 00000000 1000 0 12345 1 0000000000000000 100 0 0 10 0"
        )
        self.assertIsNotNone(tcp)
        self.assertEqual(tcp["state"], "LISTEN")
        self.assertEqual(tcp["inode"], 12345)
        self.assertEqual(tcp["uid"], 1000)

        unix = parse_net_unix_line(
            "0000000000000000: 00000002 00000000 00010000 0001 01 12345 /run/test.sock"
        )
        self.assertIsNotNone(unix)
        self.assertEqual(unix["inode"], 12345)
        self.assertEqual(unix["local"], "/run/test.sock")


class SensorTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="twelve-test-", dir=runtime))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        for path in sorted(self.tmp.rglob("*"), reverse=True):
            try:
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink()
            except OSError:
                pass
        try:
            self.tmp.rmdir()
        except OSError:
            pass

    def test_fs_sensor(self) -> None:
        root = self.tmp / "root"
        (root / "sub").mkdir(parents=True)
        (root / "hello.txt").write_text("hello", encoding="utf-8")
        (root / "sub" / "world.txt").write_text("world", encoding="utf-8")
        graph = FsSensor(roots=(root,), max_depth=3).scan()
        kinds = graph.stats()["node_kinds"]
        self.assertGreaterEqual(kinds.get("dir", 0), 2)
        self.assertGreaterEqual(kinds.get("file", 0), 2)
        self.assertGreaterEqual(graph.stats()["edge_kinds"].get("contains", 0), 3)

    def test_proc_sensor_with_fake_proc(self) -> None:
        proc = self.tmp / "proc"
        pid_dir = proc / "123"
        (pid_dir / "fd").mkdir(parents=True)
        (proc / "net").mkdir(parents=True)
        (proc / "self").mkdir(parents=True)
        (pid_dir / "stat").write_text(fake_stat(), encoding="utf-8")
        (pid_dir / "status").write_text(STATUS, encoding="utf-8")
        (pid_dir / "cmdline").write_bytes(b"bash\x00-c\x00echo hi\x00")
        os.symlink("/tmp/example", pid_dir / "exe")
        os.symlink("socket:[555]", pid_dir / "fd" / "3")
        (proc / "net" / "tcp").write_text(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
            "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 555 1\n",
            encoding="utf-8",
        )
        (proc / "self" / "mounts").write_text("proc /proc proc rw 0 0\n", encoding="utf-8")
        graph = ProcSensor(proc_root=proc).scan()
        kinds = graph.stats()["node_kinds"]
        self.assertGreaterEqual(kinds.get("process", 0), 1)
        self.assertGreaterEqual(kinds.get("socket", 0), 1)
        self.assertGreaterEqual(kinds.get("mount", 0), 1)
        edge_kinds = graph.stats()["edge_kinds"]
        self.assertGreaterEqual(edge_kinds.get("has_fd", 0), 1)
        self.assertGreaterEqual(edge_kinds.get("parent_of", 0), 0)


if __name__ == "__main__":
    unittest.main()

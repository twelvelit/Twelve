from __future__ import annotations

import fnmatch
import hashlib
import os
import shlex
import shutil
import stat as stat_module
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings


class SandboxError(Exception):
    """Raised when an action violates the sandbox policy."""


DENIED_READ_PATTERNS: tuple[str, ...] = (
    "/proc/*/environ",
    "/proc/*/mem",
    "/proc/*/pagemap",
    "/proc/kcore",
    "/proc/kmsg",
    "/proc/sysrq-trigger",
    "/proc/sys/*",
    "/sys/kernel/*",
    "/sys/firmware/*",
    "/dev/mem",
    "/dev/kmem",
    "/dev/port",
)

# Only read-only, small, deterministic commands are accepted for exec.
ALLOWED_EXEC_COMMANDS: frozenset[str] = frozenset(
    {
        "cat",
        "date",
        "df",
        "echo",
        "free",
        "head",
        "id",
        "ls",
        "ps",
        "pwd",
        "stat",
        "tail",
        "uname",
        "wc",
        "whoami",
    }
)


@dataclass(frozen=True)
class SandboxStatus:
    mode: str
    kernel_sandbox: bool
    bwrap: str | None
    network: bool
    allowed_roots: tuple[str, ...]
    writable_root: str
    workspace_root: str
    max_read_bytes: int
    max_write_bytes: int
    exec_enabled: bool
    write_enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "kernel_sandbox": self.kernel_sandbox,
            "bwrap": self.bwrap,
            "network": self.network,
            "allowed_roots": list(self.allowed_roots),
            "writable_root": self.writable_root,
            "workspace_root": self.workspace_root,
            "max_read_bytes": self.max_read_bytes,
            "max_write_bytes": self.max_write_bytes,
            "exec_enabled": self.exec_enabled,
            "write_enabled": self.write_enabled,
        }


class Sandbox:
    """Policy sandbox + optional bwrap kernel sandbox.

    The policy layer is intentionally boring: every path is resolved with
    realpath, then checked against a read allow-list. This blocks symlink
    escapes. Writes are only allowed below the dedicated scratch directory.

    `exec` is a separate, much stronger boundary: it runs through bwrap in
    unshared namespaces, with a read-only system and a writable /work.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bwrap = shutil.which("bwrap")
        self._allowed_roots = tuple(
            Path(root).expanduser().resolve() for root in settings.allowed_roots
        )
        self._writable_root = settings.sandbox_work.expanduser().resolve()
        self._workspace_root = settings.workspace_dir.expanduser().resolve()
        self._write_roots = (self._writable_root, self._workspace_root)
        self._workspace_root.mkdir(parents=True, exist_ok=True)
        settings.ensure_dirs()
        from .primitives import load_primitives

        load_primitives(settings)
        from .evolution import load_modules

        load_modules(settings)

    def status(self) -> SandboxStatus:
        return SandboxStatus(
            mode="bwrap+policy" if self.bwrap else "policy-read-only",
            kernel_sandbox=bool(self.bwrap),
            bwrap=self.bwrap,
            network=False,
            allowed_roots=tuple(str(root) for root in self._allowed_roots),
            writable_root=str(self._writable_root),
            workspace_root=str(self._workspace_root),
            max_read_bytes=self.settings.max_read_bytes,
            max_write_bytes=self.settings.max_write_bytes,
            exec_enabled=bool(self.settings.enable_exec and self.bwrap),
            write_enabled=True,
        )

    def _real(self, path: str | os.PathLike[str]) -> Path:
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raw = self.settings.project_root / raw
        return Path(os.path.realpath(str(raw)))

    def _real_write(self, path: str | os.PathLike[str]) -> Path:
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raw = self._writable_root / raw
        return Path(os.path.realpath(str(raw)))

    def _is_under(self, path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _check_read(self, path: Path) -> None:
        text = str(path)
        for pattern in DENIED_READ_PATTERNS:
            if fnmatch.fnmatch(text, pattern):
                raise SandboxError(f"denied by policy: {text}")
        if not any(self._is_under(path, root) for root in self._allowed_roots):
            raise SandboxError(f"outside allowed roots: {text}")

    def _check_write(self, path: Path) -> None:
        if not any(self._is_under(path, root) for root in self._write_roots):
            roots = ", ".join(str(root) for root in self._write_roots)
            raise SandboxError(f"writes are only allowed under {roots}")
        text = str(path)
        for pattern in DENIED_READ_PATTERNS:
            if fnmatch.fnmatch(text, pattern):
                raise SandboxError(f"denied by policy: {text}")

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    def workspace_path(self, path: str | os.PathLike[str] = "") -> Path:
        """Resolve a path inside the isolated, persistent workspace."""
        raw = Path(path).expanduser()
        if raw.is_absolute():
            real = Path(os.path.realpath(str(raw)))
        else:
            real = Path(os.path.realpath(str(self._workspace_root / raw)))
        self._check_write(real)
        if not self._is_under(real, self._workspace_root):
            raise SandboxError(f"outside workspace: {real}")
        return real

    def workspace_write(
        self,
        path: str,
        content: str = "",
        *,
        append: bool = False,
    ) -> dict[str, Any]:
        target = self.workspace_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-resolve after mkdir so a symlinked parent cannot escape later.
        target = self.workspace_path(target)
        return self.write_text(str(target), {"content": content, "append": append})

    def workspace_list(self, path: str = "") -> dict[str, Any]:
        return self.list_dir(str(self.workspace_path(path)))

    def workspace_files(self, limit: int = 64) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not self._workspace_root.exists():
            return rows
        for current, dirnames, filenames in os.walk(self._workspace_root):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))[:16]
            for name in sorted(filenames)[:limit]:
                path = Path(current) / name
                try:
                    info = path.lstat()
                except OSError:
                    continue
                rows.append(
                    {
                        "path": str(path.relative_to(self._workspace_root)),
                        "size": info.st_size,
                    }
                )
                if len(rows) >= limit:
                    return rows
        return rows

    def resolve_read(self, path: str | os.PathLike[str]) -> Path:
        real = self._real(path)
        self._check_read(real)
        return real

    def resolve_write(self, path: str | os.PathLike[str]) -> Path:
        real = self._real_write(path)
        self._check_write(real)
        return real

    def policy_check(
        self,
        action: str,
        target: str,
        modifier: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Return a policy decision without executing anything.

        This is the shared applicability check used by the oracle consilium,
        the trainer and the UI. It deliberately separates "policy allows the
        action" from "the action will succeed": a missing parent directory is
        allowed by policy but still fails at runtime, which is exactly the kind
        of precondition the neural world model should learn.
        """
        action = (action or "").strip().lower()
        if not isinstance(target, str) or not target:
            return False, "empty target"

        if action == "exec":
            try:
                argv = shlex.split(target)
            except ValueError as exc:
                return False, f"cannot parse command: {exc}"
            if not argv:
                return False, "empty command"
            program = os.path.basename(argv[0])
            if program not in ALLOWED_EXEC_COMMANDS:
                return False, f"command not in allow-list: {program}"
            if not self.settings.enable_exec:
                return False, "exec is disabled by configuration"
            if not self.bwrap:
                return False, "exec requires bwrap, which is not installed"
            return True, f"allow-listed command with {len(argv)} argv element(s)"

        if action == "write":
            content = (modifier or {}).get("content", "")
            if content is None:
                content = ""
            if not isinstance(content, str):
                return False, "write content must be a string"
            try:
                data = content.encode("utf-8")
            except UnicodeEncodeError as exc:
                return False, f"content is not valid UTF-8: {exc}"
            if len(data) > self.settings.max_write_bytes:
                return False, (
                    f"content is {len(data)} bytes; limit is "
                    f"{self.settings.max_write_bytes}"
                )
            try:
                real = self.resolve_write(target)
            except SandboxError as exc:
                return False, str(exc)
            except OSError as exc:
                return False, f"{type(exc).__name__}: {exc}"
            if real.exists() and real.is_dir():
                return False, f"is a directory: {target}"
            return True, f"scratch target inside {self._writable_root}"

        if action == "search":
            pattern = (modifier or {}).get("pattern", "")
            if not isinstance(pattern, str) or not pattern:
                return False, "search requires a non-empty pattern"
            if len(pattern) > 256:
                return False, "search pattern is too long (limit 256)"
        from .primitives import REGISTRY as primitive_registry

        evolved = primitive_registry.policy_check(self, action, target, modifier)
        if evolved is not None:
            return evolved
        if action not in {"read", "stat", "list", "hash", "search"}:
            return False, f"unknown action: {action}"
        for pattern in DENIED_READ_PATTERNS:
            if fnmatch.fnmatch(target, pattern):
                return False, f"denied by policy: {target}"
        try:
            self.resolve_read(target)
        except SandboxError as exc:
            return False, str(exc)
        except OSError as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if action == "hash":
            return True, f"hash target inside allowed roots: {target}"
        if action == "search":
            return True, f"read-only search inside allowed roots: {target}"
        return True, f"path inside allowed roots: {target}"

    def write_text(
        self,
        path: str | os.PathLike[str],
        modifier: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        modifier = modifier or {}
        real = self.resolve_write(path)
        content = modifier.get("content", "")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise SandboxError("write content must be a string")
        data = content.encode("utf-8")
        if len(data) > self.settings.max_write_bytes:
            raise SandboxError(
                f"content is {len(data)} bytes; limit is {self.settings.max_write_bytes}"
            )
        append = bool(modifier.get("append", False))
        parent = real.parent
        if not parent.exists():
            raise SandboxError(f"parent directory does not exist: {parent}")
        if not parent.is_dir():
            raise SandboxError(f"parent is not a directory: {parent}")
        if real.exists() and real.is_dir():
            raise SandboxError(f"is a directory: {path}")
        existed = real.exists()
        mode = "ab" if append else "wb"
        with real.open(mode) as handle:
            handle.write(data)
        info = real.stat()
        return {
            "path": str(real),
            "bytes": len(data),
            "created": not existed,
            "existed": existed,
            "append": append,
            "mode": oct(stat_module.S_IMODE(info.st_mode)),
            "sha1": hashlib.sha1(data).hexdigest(),
        }

    def read_text(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        real = self.resolve_read(path)
        if not real.exists():
            raise SandboxError(f"not found: {path}")
        if real.is_dir():
            raise SandboxError(f"is a directory: {path}")
        with real.open("rb") as handle:
            data = handle.read(self.settings.max_read_bytes + 1)
        truncated = len(data) > self.settings.max_read_bytes
        if truncated:
            data = data[: self.settings.max_read_bytes]
        return {
            "path": str(real),
            "text": data.decode("utf-8", "replace"),
            "truncated": truncated,
            "bytes": len(data),
        }

    def hash_file(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        real = self.resolve_read(path)
        if not real.exists():
            raise SandboxError(f"not found: {path}")
        if real.is_dir():
            raise SandboxError(f"is a directory: {path}")
        size = real.stat().st_size
        if size > self.settings.max_hash_bytes:
            raise SandboxError(
                f"file is {size} bytes; hash limit is {self.settings.max_hash_bytes}"
            )
        digest = hashlib.sha256()
        with real.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return {
            "path": str(real),
            "algorithm": "sha256",
            "sha256": digest.hexdigest(),
            "bytes": size,
        }

    def search_text(
        self,
        path: str | os.PathLike[str],
        modifier: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        modifier = modifier or {}
        pattern = modifier.get("pattern", "")
        if not isinstance(pattern, str) or not pattern:
            raise SandboxError("search requires a non-empty pattern")
        if len(pattern) > 256:
            raise SandboxError("search pattern is too long (limit 256)")
        ignore_case = bool(modifier.get("ignore_case", True))
        needle = pattern.casefold() if ignore_case else pattern

        real = self.resolve_read(path)
        if not real.exists():
            raise SandboxError(f"not found: {path}")
        max_files = max(1, min(2048, int(self.settings.search_max_files)))
        max_matches = max(1, min(512, int(self.settings.search_max_matches)))
        max_file_bytes = max(1024, int(self.settings.search_max_file_bytes))

        files: list[Path] = []
        if real.is_file():
            files.append(real)
        elif real.is_dir():
            skip_dirs = {".git", "__pycache__", ".twelve", "node_modules", ".mypy_cache"}
            for root, dirnames, filenames in os.walk(real, followlinks=False):
                dirnames[:] = sorted(
                    name
                    for name in dirnames
                    if name not in skip_dirs and not name.startswith(".cache")
                )
                for name in sorted(filenames):
                    files.append(Path(root) / name)
                    if len(files) >= max_files:
                        break
                if len(files) >= max_files:
                    break
        else:
            raise SandboxError(f"not a regular file or directory: {path}")

        matches: list[dict[str, Any]] = []
        scanned = skipped = 0
        truncated = False
        for candidate in files:
            try:
                candidate_real = Path(os.path.realpath(str(candidate)))
                self._check_read(candidate_real)
            except (SandboxError, OSError):
                skipped += 1
                continue
            try:
                if candidate.is_symlink() or not candidate.is_file():
                    skipped += 1
                    continue
                size = candidate.stat().st_size
                with candidate.open("rb") as handle:
                    data = handle.read(max_file_bytes + 1)
            except OSError:
                skipped += 1
                continue
            if len(data) > max_file_bytes:
                data = data[:max_file_bytes]
                truncated = True
            if b"\x00" in data[:4096]:
                skipped += 1
                continue
            scanned += 1
            text = data.decode("utf-8", "replace")
            for line_number, line in enumerate(text.splitlines(), start=1):
                haystack = line.casefold() if ignore_case else line
                if needle in haystack:
                    matches.append(
                        {
                            "path": str(candidate_real),
                            "line": line_number,
                            "text": line.strip()[:240],
                            "match": pattern,
                        }
                    )
                    if len(matches) >= max_matches:
                        truncated = True
                        break
            if len(matches) >= max_matches:
                break
        return {
            "path": str(real),
            "pattern": pattern,
            "ignore_case": ignore_case,
            "matches": matches,
            "count": len(matches),
            "files_scanned": scanned,
            "skipped": skipped,
            "truncated": truncated,
        }

    def stat_path(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raw = self.settings.project_root / raw
        real = self._real(raw)
        self._check_read(real)
        try:
            info = os.lstat(raw)
        except FileNotFoundError:
            info = os.lstat(real)
        is_symlink = stat_module.S_ISLNK(info.st_mode)
        target = None
        if is_symlink:
            try:
                target = os.readlink(raw)
            except OSError:
                target = None
        return {
            "path": str(real),
            "requested_path": str(raw),
            "mode": oct(stat_module.S_IMODE(info.st_mode)),
            "type": _mode_type(info.st_mode),
            "size": info.st_size,
            "uid": info.st_uid,
            "gid": info.st_gid,
            "inode": info.st_ino,
            "device": info.st_dev,
            "nlink": info.st_nlink,
            "mtime": info.st_mtime,
            "is_symlink": is_symlink,
            "symlink_target": target,
        }

    def list_dir(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        real = self.resolve_read(path)
        if not real.is_dir():
            raise SandboxError(f"not a directory: {path}")
        entries: list[dict[str, Any]] = []
        with os.scandir(real) as iterator:
            for entry in iterator:
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                is_symlink = stat_module.S_ISLNK(info.st_mode)
                target = None
                if is_symlink:
                    try:
                        target = os.readlink(entry.path)
                    except OSError:
                        target = None
                entries.append(
                    {
                        "name": entry.name,
                        "type": _mode_type(info.st_mode),
                        "mode": oct(stat_module.S_IMODE(info.st_mode)),
                        "size": info.st_size,
                        "uid": info.st_uid,
                        "gid": info.st_gid,
                        "is_symlink": is_symlink,
                        "symlink_target": target,
                    }
                )
        entries.sort(key=lambda item: item["name"])
        return {"path": str(real), "entries": entries, "count": len(entries)}

    def run(self, action: str, target: str, modifier: dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        action = (action or "").strip().lower()
        if action == "read":
            result = self.read_text(target)
        elif action == "stat":
            result = self.stat_path(target)
        elif action == "list":
            result = self.list_dir(target)
        elif action == "exec":
            result = self.exec_command(target)
        elif action == "write":
            result = self.write_text(target, modifier)
        elif action == "hash":
            result = self.hash_file(target)
        elif action == "search":
            result = self.search_text(target, modifier)
        else:
            from .primitives import REGISTRY as primitive_registry

            result = primitive_registry.execute(self, action, target, modifier)
        result["action"] = action
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result

    def exec_command(self, command: str) -> dict[str, Any]:
        if not self.settings.enable_exec:
            raise SandboxError("exec is disabled by configuration")
        if not self.bwrap:
            raise SandboxError("exec requires bwrap, which is not installed")
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise SandboxError(f"cannot parse command: {exc}") from exc
        if not argv:
            raise SandboxError("empty command")
        program = os.path.basename(argv[0])
        if program not in ALLOWED_EXEC_COMMANDS:
            raise SandboxError(
                f"command not allowed: {program!r}; allowed: {', '.join(sorted(ALLOWED_EXEC_COMMANDS))}"
            )
        if any("\x00" in arg for arg in argv):
            raise SandboxError("NUL byte in command")

        bwrap_argv = self._bwrap_argv(argv)
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                bwrap_argv,
                capture_output=True,
                text=True,
                timeout=self.settings.exec_timeout_seconds,
                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"},
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "argv": argv,
                "returncode": None,
                "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
                "timed_out": True,
                "truncated": False,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        except OSError as exc:
            raise SandboxError(f"cannot start sandbox: {exc}") from exc

        stdout, out_truncated = _truncate(proc.stdout or "", self.settings.exec_max_output)
        stderr, err_truncated = _truncate(proc.stderr or "", self.settings.exec_max_output)
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": False,
            "truncated": out_truncated or err_truncated,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }

    def _bwrap_argv(self, argv: list[str]) -> list[str]:
        assert self.bwrap
        work = self.settings.sandbox_work
        work.mkdir(parents=True, exist_ok=True)
        args: list[str] = [
            self.bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--chdir",
            "/work",
            "--cap-drop",
            "ALL",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(work),
            "/work",
            "--bind",
            str(self._workspace_root),
            "/agent",
            "--ro-bind",
            str(self.settings.project_root),
            "/project",
        ]
        # Read-only system mounts needed by normal read-only tools.
        for path in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"):
            if Path(path).exists():
                args.extend(["--ro-bind-try", path, path])
        args.append("--")
        args.extend(argv)
        return args


def _mode_type(mode: int) -> str:
    if stat_module.S_ISDIR(mode):
        return "dir"
    if stat_module.S_ISLNK(mode):
        return "symlink"
    if stat_module.S_ISREG(mode):
        return "file"
    if stat_module.S_ISSOCK(mode):
        return "socket"
    if stat_module.S_ISFIFO(mode):
        return "fifo"
    if stat_module.S_ISCHR(mode):
        return "char"
    if stat_module.S_ISBLK(mode):
        return "block"
    return "other"


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text.encode("utf-8", "replace")) <= limit:
        return text, False
    encoded = text.encode("utf-8", "replace")[:limit]
    return encoded.decode("utf-8", "replace"), True

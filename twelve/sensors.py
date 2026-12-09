from __future__ import annotations

import os
import platform
import pwd
import re
import socket
import stat as stat_module
import time
from pathlib import Path
from typing import Any, Iterable

from .model import Graph, stable_id


SOCKET_FD_RE = re.compile(r"socket:\[(\d+)\]")
PIPE_FD_RE = re.compile(r"pipe:\[(\d+)\]")

TCP_STATES = {
    "01": "ESTABLISHED",
    "02": "SYN_SENT",
    "03": "SYN_RECV",
    "04": "FIN_WAIT1",
    "05": "FIN_WAIT2",
    "06": "TIME_WAIT",
    "07": "CLOSE",
    "08": "CLOSE_WAIT",
    "09": "LAST_ACK",
    "0A": "LISTEN",
    "0B": "CLOSING",
    "0C": "NEW_SYN_RECV",
}

SECRET_FLAGS = {
    "--password",
    "--passwd",
    "--token",
    "--api-key",
    "--apikey",
    "--secret",
    "--key",
    "-p",
}


def parse_proc_stat(text: str) -> dict[str, Any]:
    text = text.strip()
    left, right = text.split("(", 1)
    comm, rest = right.rsplit(")", 1)
    fields = rest.split()
    if len(fields) < 20:
        raise ValueError("short /proc/<pid>/stat")
    return {
        "pid": int(left.strip()),
        "comm": comm,
        "state": fields[0],
        "ppid": int(fields[1]),
        "num_threads": int(fields[17]),
        "starttime": int(fields[19]),
        "vsize": int(fields[20]) if len(fields) > 20 else 0,
        "rss_pages": int(fields[21]) if len(fields) > 21 else 0,
    }


def parse_status(text: str) -> dict[str, Any]:
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        raw[key.strip()] = value.strip()

    uid = None
    gid = None
    if raw.get("Uid"):
        try:
            uid = int(raw["Uid"].split()[0])
        except (ValueError, IndexError):
            uid = None
    if raw.get("Gid"):
        try:
            gid = int(raw["Gid"].split()[0])
        except (ValueError, IndexError):
            gid = None

    threads = 0
    if raw.get("Threads"):
        try:
            threads = int(raw["Threads"])
        except ValueError:
            threads = 0

    vm_rss_kb = 0
    if raw.get("VmRSS"):
        try:
            vm_rss_kb = int(raw["VmRSS"].split()[0])
        except (ValueError, IndexError):
            vm_rss_kb = 0

    return {
        "name": raw.get("Name"),
        "state": raw.get("State"),
        "uid": uid,
        "gid": gid,
        "threads": threads,
        "vm_rss_kb": vm_rss_kb,
        "vm_size_kb": raw.get("VmSize"),
        "cap_eff": raw.get("CapEff"),
        "seccomp": raw.get("Seccomp"),
        "no_new_privs": raw.get("NoNewPrivs"),
        "raw": raw,
    }


def parse_cmdline(data: bytes, max_args: int = 24, max_arg_len: int = 160) -> list[str]:
    parts = [part.decode("utf-8", "replace") for part in data.split(b"\x00") if part]
    return [part[:max_arg_len] for part in parts[:max_args]]


def redact_argv(argv: Iterable[str]) -> list[str]:
    result: list[str] = []
    redact_next = False
    for arg in argv:
        if redact_next:
            result.append("***")
            redact_next = False
            continue
        lowered = arg.lower()
        if lowered in SECRET_FLAGS:
            result.append(arg)
            redact_next = True
            continue
        if "=" in arg:
            prefix, _ = arg.split("=", 1)
            if prefix.lower() in SECRET_FLAGS:
                result.append(f"{prefix}=***")
                continue
        result.append(arg)
    return result


def parse_mounts(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        source, target, fstype, options = parts[0], parts[1], parts[2], parts[3]
        result.append(
            {
                "source": _unescape_mount(source),
                "target": _unescape_mount(target),
                "fstype": fstype,
                "options": options.split(","),
            }
        )
    return result


def _unescape_mount(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def parse_net_tcp_line(line: str, protocol: str = "tcp") -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 10 or parts[0] == "sl":
        return None
    try:
        uid = int(parts[7])
        inode = int(parts[9])
    except (ValueError, IndexError):
        return None
    state_code = parts[3].upper()
    return {
        "protocol": protocol,
        "local": parts[1],
        "remote": parts[2],
        "state_code": state_code,
        "state": TCP_STATES.get(state_code, state_code),
        "uid": uid,
        "inode": inode,
    }


def parse_net_unix_line(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 7 or parts[0] == "Num":
        return None
    try:
        inode = int(parts[6])
    except (ValueError, IndexError):
        return None
    return {
        "protocol": "unix",
        "local": parts[7] if len(parts) > 7 else "",
        "remote": "",
        "state_code": parts[5],
        "state": parts[5],
        "uid": None,
        "inode": inode,
        "type": parts[4],
        "flags": parts[3],
    }


def parse_net_tables(proc_root: Path) -> list[dict[str, Any]]:
    net_root = proc_root / "net"
    sockets: list[dict[str, Any]] = []
    for name in ("tcp", "tcp6", "udp", "udp6"):
        path = net_root / name
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        protocol = name.rstrip("6")
        for line in text.splitlines()[1:]:
            parsed = parse_net_tcp_line(line, protocol=protocol)
            if parsed:
                parsed["family"] = "ipv6" if name.endswith("6") else "ipv4"
                sockets.append(parsed)
    unix_path = net_root / "unix"
    try:
        text = unix_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for line in text.splitlines()[1:]:
        parsed = parse_net_unix_line(line)
        if parsed:
            parsed["family"] = "unix"
            sockets.append(parsed)
    return sockets


def _read_text(path: Path, limit: int = 8192) -> str | None:
    try:
        with path.open("rb") as handle:
            data = handle.read(limit)
        return data.decode("utf-8", "replace")
    except OSError:
        return None


def _readlink(path: Path) -> str | None:
    try:
        return os.readlink(path)
    except OSError:
        return None


class ProcSensor:
    """Reads real kernel metadata from /proc and turns it into a graph.

    The sensor is read-only. It never parses human-oriented command output;
    it reads the kernel structures directly.
    """

    def __init__(
        self,
        proc_root: str | Path = "/proc",
        max_processes: int = 700,
        max_fds_per_process: int = 64,
    ) -> None:
        self.proc_root = Path(proc_root)
        self.max_processes = max_processes
        self.max_fds_per_process = max_fds_per_process

    def scan(self) -> Graph:
        graph = Graph({"sensor": "proc", "proc_root": str(self.proc_root)})
        hostname = socket.gethostname()
        host_id = stable_id("host", hostname)
        uname = platform.uname()
        graph.add_node(
            "host",
            hostname,
            hostname,
            {
                "hostname": hostname,
                "system": uname.system,
                "kernel": uname.release,
                "machine": uname.machine,
                "python": platform.python_version(),
                "depth": 0,
            },
            node_id=host_id,
        )

        pids = _list_pids(self.proc_root, self.max_processes)
        process_ids: dict[int, str] = {}
        parents: dict[int, int] = {}
        fd_links: dict[int, list[str]] = {}
        users: dict[int, str] = {}

        for pid in pids:
            proc_dir = self.proc_root / str(pid)
            stat_text = _read_text(proc_dir / "stat", 4096)
            if not stat_text:
                continue
            try:
                stat = parse_proc_stat(stat_text)
            except ValueError:
                continue
            status_text = _read_text(proc_dir / "status", 16384) or ""
            status = parse_status(status_text)
            uid = status.get("uid")
            gid = status.get("gid")
            try:
                dir_info = os.lstat(proc_dir)
                if uid is None:
                    uid = dir_info.st_uid
                if gid is None:
                    gid = dir_info.st_gid
            except OSError:
                pass

            cmdline = []
            try:
                cmdline = parse_cmdline((proc_dir / "cmdline").read_bytes())
            except OSError:
                pass

            exe = _readlink(proc_dir / "exe")
            cwd = _readlink(proc_dir / "cwd")
            root = _readlink(proc_dir / "root")
            fds = _read_fd_links(proc_dir, self.max_fds_per_process)
            fd_links[pid] = fds

            node_id = stable_id("process", f"{pid}:{stat['starttime']}")
            graph.add_node(
                "process",
                f"{pid}:{stat['starttime']}",
                f"{stat['comm']} [{pid}]",
                {
                    "pid": pid,
                    "ppid": stat["ppid"],
                    "comm": stat["comm"],
                    "state": stat["state"],
                    "uid": uid,
                    "gid": gid,
                    "threads": stat["num_threads"],
                    "starttime": stat["starttime"],
                    "vsize": stat["vsize"],
                    "rss_pages": stat["rss_pages"],
                    "vm_rss_kb": status.get("vm_rss_kb", 0),
                    "cap_eff": status.get("cap_eff"),
                    "seccomp": status.get("seccomp"),
                    "no_new_privs": status.get("no_new_privs"),
                    "cmdline": redact_argv(cmdline),
                    "exe": exe,
                    "cwd": cwd,
                    "root": root,
                    "fd_count": len(fds),
                    "depth": 0,
                },
                node_id=node_id,
            )
            process_ids[pid] = node_id
            parents[pid] = stat["ppid"]

            if uid is not None:
                user_id = self._ensure_user(graph, host_id, int(uid), gid, users)
                graph.add_edge(node_id, user_id, "runs_as")

        # Parent edges are added after the first pass so parents always exist.
        for pid, ppid in parents.items():
            if ppid in process_ids and ppid != pid:
                graph.add_edge(process_ids[ppid], process_ids[pid], "parent_of")

        socket_nodes = self._add_sockets(graph, host_id)
        self._attach_fds(graph, process_ids, fd_links, socket_nodes)
        self._add_mounts(graph, host_id)

        graph.metadata.update(
            {
                "scanned_at": time.time(),
                "pids": len(process_ids),
                "sockets": len(socket_nodes),
                "users": len(users),
            }
        )
        return graph

    def _ensure_user(
        self,
        graph: Graph,
        host_id: str,
        uid: int,
        gid: int | None,
        cache: dict[int, str],
    ) -> str:
        if uid in cache:
            return cache[uid]
        try:
            entry = pwd.getpwuid(uid)
            name = entry.pw_name
            resolved_gid = entry.pw_gid
        except KeyError:
            name = str(uid)
            resolved_gid = gid or 0
        user_id = stable_id("user", str(uid))
        graph.add_node(
            "user",
            str(uid),
            name,
            {
                "uid": uid,
                "gid": resolved_gid if gid is None else gid,
                "name": name,
                "depth": 0,
            },
            node_id=user_id,
        )
        graph.add_edge(host_id, user_id, "has_user")
        cache[uid] = user_id
        return user_id

    def _add_sockets(self, graph: Graph, host_id: str) -> dict[int, str]:
        result: dict[int, str] = {}
        for info in parse_net_tables(self.proc_root):
            inode = int(info["inode"])
            node_id = stable_id("socket", str(inode))
            result[inode] = node_id
            label = f"{info['protocol']} {info.get('local', '')}".strip()
            graph.add_node(
                "socket",
                str(inode),
                label or f"socket:{inode}",
                {
                    "inode": inode,
                    "protocol": info.get("protocol"),
                    "family": info.get("family"),
                    "state": info.get("state"),
                    "local": info.get("local"),
                    "remote": info.get("remote"),
                    "uid": info.get("uid"),
                    "type": info.get("type"),
                    "flags": info.get("flags"),
                    "depth": 0,
                },
                node_id=node_id,
            )
            if info.get("uid") is not None:
                user_id = stable_id("user", str(info["uid"]))
                if user_id in graph.nodes:
                    graph.add_edge(node_id, user_id, "owned_by")
        return result

    def _attach_fds(
        self,
        graph: Graph,
        process_ids: dict[int, str],
        fd_links: dict[int, list[str]],
        socket_nodes: dict[int, str],
    ) -> None:
        for pid, links in fd_links.items():
            process_id = process_ids.get(pid)
            if not process_id:
                continue
            for index, link in enumerate(links):
                socket_match = SOCKET_FD_RE.fullmatch(link)
                if socket_match:
                    inode = int(socket_match.group(1))
                    socket_id = socket_nodes.get(inode) or stable_id("socket", str(inode))
                    if socket_id not in graph.nodes:
                        graph.add_node(
                            "socket",
                            str(inode),
                            f"socket:{inode}",
                            {"inode": inode, "depth": 0},
                            node_id=socket_id,
                        )
                    socket_nodes.setdefault(inode, socket_id)
                    graph.add_edge(
                        process_id,
                        socket_id,
                        "has_fd",
                        {"fd": index, "target": link},
                    )
                    continue
                pipe_match = PIPE_FD_RE.fullmatch(link)
                if pipe_match:
                    inode = int(pipe_match.group(1))
                    pipe_id = stable_id("pipe", str(inode))
                    graph.add_node(
                        "pipe",
                        str(inode),
                        f"pipe:{inode}",
                        {"inode": inode, "depth": 0},
                        node_id=pipe_id,
                    )
                    graph.add_edge(
                        process_id,
                        pipe_id,
                        "has_fd",
                        {"fd": index, "target": link},
                    )
                    continue
                if link.startswith("/"):
                    file_id = stable_id("file", link)
                    if file_id not in graph.nodes:
                        graph.add_node(
                            "file",
                            link,
                            Path(link).name or link,
                            {
                                "path": link,
                                "depth": 0,
                                "source": "fd",
                            },
                            node_id=file_id,
                        )
                    graph.add_edge(
                        process_id,
                        file_id,
                        "has_fd",
                        {"fd": index, "target": link},
                    )

    def _add_mounts(self, graph: Graph, host_id: str) -> None:
        text = _read_text(self.proc_root / "self" / "mounts", 262144) or ""
        if not text:
            text = _read_text(self.proc_root / "mounts", 262144) or ""
        for mount in parse_mounts(text):
            key = f"{mount['target']}|{mount['source']}|{mount['fstype']}"
            mount_id = stable_id("mount", key)
            graph.add_node(
                "mount",
                key,
                mount["target"],
                {
                    "source": mount["source"],
                    "target": mount["target"],
                    "fstype": mount["fstype"],
                    "options": mount["options"],
                    "depth": 0,
                },
                node_id=mount_id,
            )
            graph.add_edge(host_id, mount_id, "has_mount")
            target_id = stable_id("dir", mount["target"])
            graph.add_node(
                "dir",
                mount["target"],
                mount["target"],
                {"path": mount["target"], "depth": 0, "source": "mount"},
                node_id=target_id,
            )
            graph.add_edge(mount_id, target_id, "mounted_at")


class FsSensor:
    """Read-only filesystem walker with depth and entry budgets."""

    DEFAULT_EXCLUDES = {
        ".git",
        "__pycache__",
        ".twelve",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        "dist",
        "build",
        ".idea",
        ".vscode",
    }

    def __init__(
        self,
        roots: Iterable[str | Path],
        max_depth: int = 4,
        max_entries: int = 1600,
        excludes: Iterable[str] | None = None,
    ) -> None:
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self.max_depth = max_depth
        self.max_entries = max_entries
        self.excludes = set(self.DEFAULT_EXCLUDES)
        if excludes:
            self.excludes.update(excludes)

    def scan(self) -> Graph:
        graph = Graph({"sensor": "fs", "roots": [str(root) for root in self.roots]})
        budget = {"entries": 0}
        for root in self.roots:
            if not root.exists() or not root.is_dir():
                continue
            self._add_dir(graph, root, depth=0)
            self._walk(graph, root, depth=0, budget=budget)
        graph.metadata.update(
            {
                "scanned_at": time.time(),
                "entries": budget["entries"],
                "max_depth": self.max_depth,
            }
        )
        return graph

    def _add_dir(self, graph: Graph, path: Path, depth: int) -> str:
        path_str = os.path.abspath(str(path))
        node_id = stable_id("dir", path_str)
        try:
            info = os.lstat(path)
            features = _fs_features(path, info, depth, is_dir=True)
        except OSError:
            features = {"path": path_str, "depth": depth, "is_dir": True}
        graph.add_node(
            "dir",
            path_str,
            path.name or path_str,
            features,
            node_id=node_id,
        )
        return node_id

    def _walk(self, graph: Graph, directory: Path, depth: int, budget: dict[str, int]) -> None:
        if depth >= self.max_depth or budget["entries"] >= self.max_entries:
            return
        parent_id = stable_id("dir", os.path.abspath(str(directory)))
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda item: item.name)
        except OSError:
            return
        for entry in entries:
            if budget["entries"] >= self.max_entries:
                break
            if entry.name in self.excludes:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            is_dir = stat_module.S_ISDIR(info.st_mode) and not stat_module.S_ISLNK(info.st_mode)
            path = Path(entry.path)
            path_str = os.path.abspath(entry.path)
            if is_dir:
                node_id = stable_id("dir", path_str)
                graph.add_node(
                    "dir",
                    path_str,
                    entry.name,
                    _fs_features(path, info, depth + 1, is_dir=True),
                    node_id=node_id,
                )
            else:
                node_id = stable_id("file", path_str)
                graph.add_node(
                    "file",
                    path_str,
                    entry.name,
                    _fs_features(path, info, depth + 1, is_dir=False),
                    node_id=node_id,
                )
            graph.add_edge(parent_id, node_id, "contains")
            budget["entries"] += 1
            if is_dir:
                self._walk(graph, path, depth + 1, budget)


def _fs_features(path: Path, info: os.stat_result, depth: int, is_dir: bool) -> dict[str, Any]:
    is_symlink = stat_module.S_ISLNK(info.st_mode)
    target = None
    if is_symlink:
        target = _readlink(path)
    return {
        "path": os.path.abspath(str(path)),
        "name": path.name,
        "depth": depth,
        "is_dir": is_dir,
        "is_symlink": is_symlink,
        "symlink_target": target,
        "mode": oct(stat_module.S_IMODE(info.st_mode)),
        "uid": info.st_uid,
        "gid": info.st_gid,
        "size": info.st_size,
        "inode": info.st_ino,
        "device": info.st_dev,
        "nlink": info.st_nlink,
        "mtime": info.st_mtime,
        "suid": bool(info.st_mode & stat_module.S_ISUID),
        "sgid": bool(info.st_mode & stat_module.S_ISGID),
        "sticky": bool(info.st_mode & stat_module.S_ISVTX),
        "suffix": path.suffix,
    }


def _list_pids(proc_root: Path, limit: int) -> list[int]:
    try:
        names = os.listdir(proc_root)
    except OSError:
        return []
    pids = sorted(int(name) for name in names if name.isdigit())
    return pids[:limit]


def _read_fd_links(proc_dir: Path, limit: int) -> list[str]:
    fd_dir = proc_dir / "fd"
    links: list[str] = []
    try:
        with os.scandir(fd_dir) as iterator:
            entries = sorted(iterator, key=lambda item: item.name)
    except OSError:
        return links
    for entry in entries[:limit]:
        link = _readlink(Path(entry.path))
        if link:
            links.append(link)
    return links

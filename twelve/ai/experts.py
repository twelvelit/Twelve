from __future__ import annotations

import stat as stat_module
from typing import Any

from ..model import Node
from .base import AnalysisContext, Expert, Hypothesis
from .evolved import evolved_experts


SUSPICIOUS_TOKENS: tuple[str, ...] = (
    "/dev/tcp/",
    "base64",
    "bash -i",
    "chmod +x",
    "curl",
    "mkfifo",
    "nc ",
    "ncat",
    "openssl s_client",
    "python -c",
    "socat",
    "wget",
)

SERVICE_COMMS: frozenset[str] = frozenset(
    {
        "containerd",
        "cron",
        "crond",
        "dbus-daemon",
        "docker",
        "login",
        "NetworkManager",
        "polkitd",
        "sshd",
        "sudo",
        "systemd",
    }
)

SENSITIVE_PATHS: tuple[str, ...] = (
    "/etc/passwd",
    "/etc/shadow",
    "/etc/sudoers",
    "/etc/ssh/",
    "/root/",
    "/.ssh/",
    "/proc/sys/",
)


def _mode_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value:
        try:
            return int(value, 8) if value.startswith("0") else int(value)
        except ValueError:
            return None
    return None


def _cmdline(node: Node) -> str:
    raw = node.features.get("cmdline")
    if isinstance(raw, list):
        return " ".join(str(item) for item in raw)
    if isinstance(raw, str):
        return raw
    return ""


def _suspicious_cmdline(node: Node) -> bool:
    text = _cmdline(node).lower()
    return any(token in text for token in SUSPICIOUS_TOKENS)


def _is_root(node: Node) -> bool:
    return node.features.get("uid") == 0


def _is_suid(node: Node) -> bool:
    if node.features.get("suid"):
        return True
    mode = _mode_int(node.features.get("mode"))
    return bool(mode and mode & stat_module.S_ISUID)


def _is_sgid(node: Node) -> bool:
    if node.features.get("sgid"):
        return True
    mode = _mode_int(node.features.get("mode"))
    return bool(mode and mode & stat_module.S_ISGID)


def _is_world_writable(node: Node) -> bool:
    mode = _mode_int(node.features.get("mode"))
    return bool(mode and mode & 0o002 and not node.features.get("is_dir"))


def _sensitive_path(node: Node) -> bool:
    path = str(node.features.get("path") or node.label or "")
    return any(path.startswith(prefix) for prefix in SENSITIVE_PATHS)


def _remote_is_external(value: Any) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return False
    host = text.rsplit(":", 1)[0]
    return host.strip("0:") not in {"", "0"}


def _process_score(node: Node) -> int:
    score = 0
    if _is_root(node):
        score += 40
    comm = str(node.features.get("comm") or "").lower()
    if comm in SERVICE_COMMS:
        score += 18
    if _suspicious_cmdline(node):
        score += 45
    try:
        score += min(22, int(node.features.get("fd_count") or 0))
    except (TypeError, ValueError):
        pass
    if node.features.get("state") == "R":
        score += 2
    if node.features.get("seccomp") in {0, "0"}:
        score += 4
    return score


def _file_score(node: Node) -> int:
    score = 0
    if _is_suid(node):
        score += 60
    if _is_sgid(node):
        score += 32
    if _is_world_writable(node):
        score += 36
    if _sensitive_path(node):
        score += 30
    if node.features.get("is_symlink") or node.features.get("symlink_target"):
        score += 6
    try:
        size = int(node.features.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    if size > 1_048_576:
        score += 4
    return score


def _socket_score(node: Node) -> int:
    score = 0
    if str(node.features.get("state") or "").upper() == "LISTEN":
        score += 50
    if _remote_is_external(node.features.get("remote")):
        score += 34
    if node.features.get("protocol") == "unix":
        score += 8
    if node.features.get("uid") == 0:
        score += 12
    return score


class ProcessExpert(Expert):
    id = "process_recon"
    name = "Process Recon"
    domain = "process"
    description = "Reads /proc metadata for live processes: status, cmdline, file descriptors."
    version = "0.2.0"
    priority = 80
    handles = ("process",)
    tags = ("recon", "process", "procfs")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind == "process":
            result.extend(self._inspect(context, focus, priority=96))
            return result

        candidates = context.interesting_nodes("process", _process_score, limit=4)
        if focus is not None and focus.kind not in {"process"}:
            candidates = candidates[:2]
        for index, node in enumerate(candidates):
            priority = 70 - index * 6
            result.extend(self._inspect(context, node, priority=priority, deep=index == 0))
        return result

    def _inspect(
        self,
        context: AnalysisContext,
        node: Node,
        *,
        priority: int,
        deep: bool = True,
    ) -> list[Hypothesis]:
        status_path = context.process_path(node, "status")
        if status_path is None:
            return []
        pid = int(node.features.get("pid"))
        uid = node.features.get("uid")
        tags = ["procfs", f"pid:{pid}"]
        if uid == 0:
            tags.append("root")
        if _suspicious_cmdline(node):
            tags.append("suspicious-cmdline")
        hypotheses = [
            self.make_hypothesis(
                context,
                title=f"Inspect {node.features.get('comm') or 'process'} [{pid}] status",
                summary=(
                    "Read Uid, CapEff, Seccomp, NoNewPrivs and VmRSS from /proc to "
                    "classify the process runtime boundary."
                ),
                action="stat",
                target=status_path,
                target_node=node,
                tags=tags + ["status"],
                priority=priority,
            )
        ]
        if deep:
            cmdline_path = context.process_path(node, "cmdline")
            if cmdline_path:
                hypotheses.append(
                    self.make_hypothesis(
                        context,
                        title=f"Read argv of {node.features.get('comm') or 'process'} [{pid}]",
                        summary="Confirm the actual command line, redacted by the sensor before graph insertion.",
                        action="read",
                        target=cmdline_path,
                        target_node=node,
                        tags=tags + ["cmdline"],
                        priority=priority - 8,
                    )
                )
            if int(node.features.get("fd_count") or 0) > 0:
                fd_path = context.process_path(node, "fd")
                if fd_path:
                    hypotheses.append(
                        self.make_hypothesis(
                            context,
                            title=f"List open descriptors of [{pid}]",
                            summary="Enumerate fd links to connect this process to sockets, pipes and files.",
                            action="list",
                            target=fd_path,
                            target_node=node,
                            tags=tags + ["fds"],
                            priority=priority - 15,
                        )
                    )
        return hypotheses


class FilesystemExpert(Expert):
    id = "fs_recon"
    name = "Filesystem Recon"
    domain = "filesystem"
    description = "Finds SUID, SGID, writable and sensitive files, then proposes stat/read/list."
    version = "0.2.0"
    priority = 72
    handles = ("file", "dir")
    tags = ("recon", "filesystem", "permissions")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind in {"file", "dir"}:
            result.extend(self._inspect(context, focus, priority=95))
            return result

        candidates = [
            node
            for node in context.interesting_nodes("file", _file_score, limit=5)
            if node.features.get("path")
        ]
        for index, node in enumerate(candidates[:4]):
            result.extend(self._inspect(context, node, priority=68 - index * 6, include_read=index == 0))

        sandbox = context.sandbox
        if sandbox is not None:
            scratch = getattr(getattr(sandbox, "settings", None), "sandbox_work", None)
            if scratch is not None:
                target = str(scratch / "fundamental-write.txt")
                result.append(
                    self.make_hypothesis(
                        context,
                        title="Write a fundamental probe file",
                        summary=(
                            "Create a bounded UTF-8 file in the writable scratch root. "
                            "This is the primitive the neural world model learns first: "
                            "path, parent, size and permission preconditions."
                        ),
                        action="write",
                        target=target,
                        target_node=None,
                        tags=["write", "sandbox", "fundamental"],
                        priority=52,
                        modifier={"content": "twelve: fundamental write probe\n"},
                    )
                )
        return result

    def _inspect(
        self,
        context: AnalysisContext,
        node: Node,
        *,
        priority: int,
        include_read: bool = True,
    ) -> list[Hypothesis]:
        path = node.features.get("path")
        if not path:
            return []
        tags: list[str] = []
        if _is_suid(node):
            tags.append("suid")
        if _is_sgid(node):
            tags.append("sgid")
        if _is_world_writable(node):
            tags.append("world-writable")
        if _sensitive_path(node):
            tags.append("sensitive-path")
        hypotheses = [
            self.make_hypothesis(
                context,
                title=f"Stat {node.label}",
                summary="Confirm mode, owner, inode and symlink target for this filesystem object.",
                action="stat",
                target=str(path),
                target_node=node,
                tags=tags + ["stat"],
                priority=priority,
            )
        ]
        if node.kind == "dir":
            hypotheses.append(
                self.make_hypothesis(
                    context,
                    title=f"List {node.label}",
                    summary="Enumerate direct children without recursing, staying inside the sandbox root.",
                    action="list",
                    target=str(path),
                    target_node=node,
                    tags=tags + ["list"],
                    priority=priority - 10,
                )
            )
        elif include_read and not node.features.get("is_symlink"):
            size = 0
            try:
                size = int(node.features.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            if 0 < size <= 262_144:
                hypotheses.append(
                    self.make_hypothesis(
                        context,
                        title=f"Read {node.label}",
                        summary="Read a bounded text sample of the file through the policy sandbox.",
                        action="read",
                        target=str(path),
                        target_node=node,
                        tags=tags + ["read"],
                        priority=priority - 18,
                    )
                )
        return hypotheses


class NetworkExpert(Expert):
    id = "net_recon"
    name = "Network Recon"
    domain = "network"
    description = "Correlates sockets with owning processes and inspects listening or external endpoints."
    version = "0.2.0"
    priority = 78
    handles = ("socket",)
    tags = ("recon", "network", "sockets")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind == "socket":
            result.extend(self._inspect_socket(context, focus, priority=97))
            return result

        candidates = context.interesting_nodes("socket", _socket_score, limit=5)
        for index, socket_node in enumerate(candidates[:4]):
            result.extend(self._inspect_socket(context, socket_node, priority=70 - index * 7))
        if len(result) < 3:
            fallback = self._fallback_table(context)
            if fallback:
                result.append(fallback)
        return result

    def _inspect_socket(self, context: AnalysisContext, node: Node, *, priority: int) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        protocol = str(node.features.get("protocol") or "")
        state = str(node.features.get("state") or "")
        tags = ["socket", protocol or "unknown"]
        if state.upper() == "LISTEN":
            tags.append("listening")
        if _remote_is_external(node.features.get("remote")):
            tags.append("external")
        owners = context.owners_of_socket(node.id)
        for owner in owners[:2]:
            status_path = context.process_path(owner, "status")
            if not status_path:
                continue
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Inspect owner {owner.features.get('comm') or owner.label}",
                    summary=(
                        f"Socket {node.label} is held by PID {owner.features.get('pid')}; "
                        "stat its status to classify the network service boundary."
                    ),
                    action="stat",
                    target=status_path,
                    target_node=owner,
                    tags=tags + ["owner"],
                    priority=priority,
                )
            )
        if not result:
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Inspect dangling socket {node.label}",
                    summary="No process owner was found in the graph; inspect the kernel socket table directly.",
                    action="read",
                    target="/proc/net/unix" if protocol == "unix" else "/proc/net/tcp",
                    target_node=node,
                    tags=tags + ["dangling"],
                    priority=priority - 10,
                )
            )
        return result

    def _fallback_table(self, context: AnalysisContext) -> Hypothesis | None:
        if not context.nodes("socket"):
            return None
        return self.make_hypothesis(
            context,
            title="Read kernel TCP table",
            summary="No high-value socket owner was found; sample the raw TCP table for listening endpoints.",
            action="read",
            target="/proc/net/tcp",
            target_node=None,
            tags=["socket", "kernel-table"],
            priority=40,
        )


class PrivilegeExpert(Expert):
    id = "privilege_recon"
    name = "Privilege Recon"
    domain = "privilege"
    description = "Focuses on root processes, SUID/SGID files and capability/seccomp boundaries."
    version = "0.2.0"
    priority = 84
    handles = ("user", "process", "file")
    tags = ("privilege", "root", "capabilities")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind == "process" and _is_root(focus):
            status_path = context.process_path(focus, "status")
            if status_path:
                result.append(
                    self.make_hypothesis(
                        context,
                        title=f"Audit root boundary of {focus.label}",
                        summary="Read Uid, CapEff, CapBnd, Seccomp and NoNewPrivs for a root-owned process.",
                        action="read",
                        target=status_path,
                        target_node=focus,
                        tags=["privilege", "root", "status"],
                        priority=99,
                    )
                )
        if focus is not None:
            if focus.kind == "user":
                related = [
                    node
                    for node in context.nodes("process")
                    if node.features.get("uid") == focus.features.get("uid")
                ]
                related.sort(key=_process_score, reverse=True)
                for index, node in enumerate(related[:3]):
                    status_path = context.process_path(node, "status")
                    if not status_path:
                        continue
                    result.append(
                        self.make_hypothesis(
                            context,
                            title=f"Inspect {node.features.get('comm') or node.label} as {focus.label}",
                            summary="Read the process status to verify credentials and capability boundary for this user.",
                            action="stat",
                            target=status_path,
                            target_node=node,
                            tags=["privilege", "identity", f"uid:{focus.features.get('uid')}"],
                            priority=84 - index * 8,
                        )
                    )
                if focus.features.get("uid") == 0:
                    result.append(
                        self.make_hypothesis(
                            context,
                            title="Inspect current process credentials",
                            summary="Compare the observer process credentials with the root user node.",
                            action="read",
                            target="/proc/self/status",
                            target_node=focus,
                            tags=["privilege", "identity"],
                            priority=90,
                        )
                    )
            elif focus.kind == "file" and (_is_suid(focus) or _is_sgid(focus)):
                path = focus.features.get("path")
                if path:
                    result.append(
                        self.make_hypothesis(
                            context,
                            title=f"Audit privileged file {focus.label}",
                            summary="Stat a SUID/SGID file and confirm owner, mode and inode.",
                            action="stat",
                            target=str(path),
                            target_node=focus,
                            tags=["privilege", "suid" if _is_suid(focus) else "sgid"],
                            priority=92,
                        )
                    )
            return result

        root_processes = [
            node
            for node in context.nodes("process")
            if _is_root(node)
        ]
        root_processes.sort(key=_process_score, reverse=True)
        for index, node in enumerate(root_processes[:3]):
            status_path = context.process_path(node, "status")
            if not status_path:
                continue
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Read root process {node.features.get('comm') or node.label}",
                    summary="Check CapEff, CapBnd, Seccomp and NoNewPrivs on a UID 0 process.",
                    action="read",
                    target=status_path,
                    target_node=node,
                    tags=["privilege", "root", "capabilities"],
                    priority=74 - index * 7,
                )
            )

        privileged_files = [
            node
            for node in context.nodes("file")
            if _is_suid(node) or _is_sgid(node)
        ]
        privileged_files.sort(key=_file_score, reverse=True)
        for index, node in enumerate(privileged_files[:2]):
            path = node.features.get("path")
            if not path:
                continue
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Audit privileged file {node.label}",
                    summary="Stat a SUID/SGID file and confirm owner, mode and inode.",
                    action="stat",
                    target=str(path),
                    target_node=node,
                    tags=["privilege", "suid" if _is_suid(node) else "sgid"],
                    priority=64 - index * 8,
                )
            )
        return result


class MountExpert(Expert):
    id = "mount_recon"
    name = "Mount Recon"
    domain = "mount"
    description = "Reads the mount table and checks filesystem options relevant to isolation."
    version = "0.2.0"
    priority = 58
    handles = ("mount",)
    tags = ("recon", "mounts", "isolation")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind == "mount":
            target = focus.features.get("target")
            if isinstance(target, str) and target.startswith("/"):
                result.append(
                    self.make_hypothesis(
                        context,
                        title=f"Stat mount target {target}",
                        summary="Confirm that the mount point exists and check its mode and owner.",
                        action="stat",
                        target=target,
                        target_node=focus,
                        tags=["mount", "target"],
                        priority=88,
                    )
                )
        if context.nodes("mount"):
            result.append(
                self.make_hypothesis(
                    context,
                    title="Read mount table",
                    summary="Inspect source, target, fstype and options such as noexec, nosuid and ro.",
                    action="read",
                    target="/proc/self/mounts",
                    target_node=None,
                    tags=["mount", "table"],
                    priority=62 if focus is None else 80,
                )
            )
        return result


class SystemExpert(Expert):
    id = "system_recon"
    name = "System Recon"
    domain = "system"
    description = "Baseline orientation primitives when the graph has no strong focus."
    version = "0.2.0"
    priority = 30
    handles = ()
    tags = ("recon", "baseline")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is None:
            result.append(
                self.make_hypothesis(
                    context,
                    title="List project root",
                    summary="Sample the scanned project tree through the policy sandbox.",
                    action="list",
                    target=".",
                    target_node=None,
                    tags=["baseline", "filesystem"],
                    priority=34,
                )
            )
            result.append(
                self.make_hypothesis(
                    context,
                    title="Kernel identity",
                    summary="Baseline uname -a through the bwrap read-only sandbox.",
                    action="exec",
                    target="uname -a",
                    target_node=None,
                    tags=["baseline", "kernel"],
                    priority=26,
                )
            )
        elif focus.kind in {"pipe"}:
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Inspect pipe {focus.label}",
                    summary="Pipes have no path; fall back to a system baseline instead.",
                    action="exec",
                    target="uname -a",
                    target_node=focus,
                    tags=["baseline", "pipe"],
                    priority=24,
                )
            )
        return result


class HardeningExpert(Expert):
    """Architectural module: dedicated defensive posture and fingerprints.

    It is only instantiated when the current model carries the
    ``expert_hardening_recon`` head. It proposes the new read-only ``hash`` and
    ``search`` primitives and never mutates anything.
    """

    id = "hardening_recon"
    name = "Hardening Recon"
    domain = "hardening"
    description = (
        "Fingerprints sensitive/executable files and searches project text for "
        "credential-like tokens without leaving the allowed roots."
    )
    version = "0.1.0"
    priority = 66
    handles = ("file", "dir", "process")
    tags = ("defense", "hardening", "hash", "search")

    def analyze(self, context: AnalysisContext) -> list[Hypothesis]:
        result: list[Hypothesis] = []
        focus = context.focus
        if focus is not None and focus.kind in {"file", "dir"}:
            result.extend(self._inspect(context, focus, priority=90))
            return result

        candidates = [
            node
            for node in context.interesting_nodes("file", _file_score, limit=4)
            if node.features.get("path")
        ]
        for index, node in enumerate(candidates[:2]):
            result.extend(self._inspect(context, node, priority=64 - index * 6))

        sandbox = context.sandbox
        settings = getattr(sandbox, "settings", None)
        project = getattr(settings, "project_root", None)
        scratch = getattr(settings, "sandbox_work", None)
        target = project or scratch
        if target is not None:
            result.append(
                self.make_hypothesis(
                    context,
                    title="Search project text for credential markers",
                    summary=(
                        "Literal, case-insensitive search for password/token/secret "
                        "markers under the allowed project root. Read-only and capped."
                    ),
                    action="search",
                    target=str(target),
                    target_node=None,
                    tags=["hardening", "search", "credentials"],
                    priority=58,
                    modifier={"pattern": "password", "ignore_case": True},
                )
            )
        return result

    def _inspect(
        self,
        context: AnalysisContext,
        node: Node,
        *,
        priority: int,
    ) -> list[Hypothesis]:
        path = node.features.get("path")
        if not path:
            return []
        tags = ["hardening"]
        if _sensitive_path(node):
            tags.append("sensitive-path")
        if _is_suid(node) or _is_sgid(node):
            tags.append("elevated")
        if _is_world_writable(node):
            tags.append("world-writable")
        result: list[Hypothesis] = []
        if node.kind == "file":
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Fingerprint {node.label}",
                    summary="Compute a bounded SHA-256 fingerprint for integrity and change tracking.",
                    action="hash",
                    target=str(path),
                    target_node=node,
                    tags=tags + ["hash"],
                    priority=priority,
                )
            )
            result.append(
                self.make_hypothesis(
                    context,
                    title=f"Search text near {node.label}",
                    summary="Search the target path for defensive markers using the literal search primitive.",
                    action="search",
                    target=str(path),
                    target_node=node,
                    tags=tags + ["search"],
                    priority=priority - 12,
                    modifier={"pattern": "password", "ignore_case": True},
                )
            )
        return result


def default_experts(module_ids: set[str] | None = None) -> list[Expert]:
    experts: list[Expert] = [
        PrivilegeExpert(),
        ProcessExpert(),
        NetworkExpert(),
        FilesystemExpert(),
        MountExpert(),
        SystemExpert(),
    ]
    module_ids = module_ids or set()
    if "expert_hardening_recon" in module_ids:
        experts.append(HardeningExpert())
    experts.extend(evolved_experts(module_ids))
    return experts


_ROUTE_GOAL_BONUS = {
    "recon": {"process": 0.02, "filesystem": 0.01, "network": 0.01},
    "privilege": {"privilege": 0.08},
    "network": {"network": 0.08},
    "defense": {"privilege": 0.04, "process": 0.02},
}


def explain_route(experts: list[Expert], context: AnalysisContext) -> list[dict[str, Any]]:
    focus = context.focus
    focus_kind = focus.kind if focus else "global"
    goal_bonus = _ROUTE_GOAL_BONUS.get(context.goal, {})
    rows: list[dict[str, Any]] = []
    for expert in experts:
        active = expert.can_handle(context)
        if focus is None:
            score = expert.priority / 100 if not expert.handles else 0.45
            reason = "global scan" if not expert.handles else "eligible for global scan"
        elif active:
            score = 0.96 if focus_kind in expert.handles else 0.55
            reason = f"focus kind '{focus_kind}' is handled by {expert.name}"
        else:
            score = 0.08
            reason = f"focus kind '{focus_kind}' is outside {expert.name}"
        score = min(1.0, score + goal_bonus.get(expert.domain, 0.0))
        rows.append(
            {
                "expert_id": expert.id,
                "active": active,
                "score": round(score, 4),
                "reason": reason,
                "priority": expert.priority,
            }
        )
    rows.sort(key=lambda row: (not row["active"], -row["score"], -row["priority"]))
    return rows

from __future__ import annotations

import shlex
import stat as stat_module
from typing import Any

from ..model import Node
from ..sandbox import ALLOWED_EXEC_COMMANDS, DENIED_READ_PATTERNS, SandboxError
from .base import AnalysisContext, Hypothesis, Oracle, OraclePrediction
from .evolved import evolved_oracles


class ApplicabilityOracle(Oracle):
    id = "oracle_applicability"
    name = "Applicability Oracle"
    target = "preconditions"
    description = "Static policy check: can this primitive run in the sandbox at all?"
    version = "0.2.0"
    weight = 0.30

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        action = hypothesis.action.action
        target = hypothesis.action.target
        allowed, reason = _policy_check(
            action, target, context, hypothesis.action.modifier
        )
        return OraclePrediction(
            oracle_id=self.id,
            target=target,
            value={"allowed": allowed, "reason": reason},
            confidence=0.97,
            rationale=reason,
            details={"action": action, "policy": "allow-list + realpath + deny-list"},
            score=1.0 if allowed else 0.0,
        )


class ExitCodeOracle(Oracle):
    id = "oracle_exit"
    name = "Exit Code Oracle"
    target = "returncode"
    description = "Predicts the success bucket of a primitive before it is executed."
    version = "0.2.0"
    weight = 0.18

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        action = hypothesis.action.action
        target = hypothesis.action.target
        allowed, reason = _policy_check(
            action, target, context, hypothesis.action.modifier
        )
        node = _target_node(hypothesis, context)

        if not allowed:
            value = "EPERM"
            confidence = 0.92
            rationale = f"policy denies the primitive: {reason}"
            score = 0.2
        elif action == "exec":
            value = "0"
            confidence = 0.88
            rationale = "allow-listed read-only command in a bwrap namespace"
            score = 0.95
        elif node is not None:
            value = "0"
            confidence = 0.86
            rationale = "target node already exists in the graph snapshot"
            score = 0.95
        else:
            value = "0"
            confidence = 0.62
            rationale = "target is allowed by policy but has no graph node to confirm existence"
            score = 0.8
        return OraclePrediction(
            oracle_id=self.id,
            target=target,
            value=value,
            confidence=confidence,
            rationale=rationale,
            details={"action": action, "allowed": allowed},
            score=score,
        )


class GraphDeltaOracle(Oracle):
    id = "oracle_delta"
    name = "Graph Delta Oracle"
    target = "graph_delta"
    description = "Predicts whether the local graph neighborhood will change after the primitive."
    version = "0.2.0"
    weight = 0.16

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        action = hypothesis.action.action
        node = _target_node(hypothesis, context)
        degree = context.degree(node.id) if node else 0
        if action in {"read", "stat"}:
            delta = {
                "changed": False,
                "add_nodes": 0,
                "remove_nodes": 0,
                "add_edges": 0,
                "note": "read-only metadata access does not mutate topology",
            }
            score = 0.5
            confidence = 0.9
        elif action == "list":
            predicted = min(24, max(0, degree))
            delta = {
                "changed": predicted > 0,
                "add_nodes": predicted,
                "add_edges": predicted,
                "remove_nodes": 0,
                "note": "directory listing may reveal children that were not scanned before",
            }
            score = 0.62 if predicted else 0.45
            confidence = 0.64
        elif action == "write":
            delta = {
                "changed": True,
                "add_nodes": 1,
                "add_edges": 1,
                "remove_nodes": 0,
                "note": "a file appears or changes inside the writable scratch root",
            }
            score = 0.7
            confidence = 0.82
        elif action == "exec":
            delta = {
                "changed": True,
                "add_nodes": 1,
                "add_edges": 1,
                "remove_nodes": 0,
                "note": "a transient sandbox process may appear in /proc",
            }
            score = 0.56
            confidence = 0.58
        else:
            delta = {"changed": False, "note": "unknown action"}
            score = 0.4
            confidence = 0.4
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value=delta,
            confidence=confidence,
            rationale=delta["note"],
            details={"target_node_id": hypothesis.action.target_node_id, "degree": degree},
            score=score,
        )


class SimilarityOracle(Oracle):
    id = "oracle_similarity"
    name = "Similarity Oracle"
    target = "pattern_class"
    description = "Matches the target against static security-relevant patterns."
    version = "0.2.0"
    weight = 0.18

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        node = _target_node(hypothesis, context)
        classes = _classify(node) if node else []
        risk = max((item["risk"] for item in classes), default=0.0)
        confidence = 0.78 if node is not None else 0.35
        if classes:
            labels = ", ".join(item["label"] for item in classes)
            rationale = f"matched classes: {labels}"
        else:
            rationale = "no known static pattern matched the target"
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value={"classes": classes, "risk": round(risk, 4)},
            confidence=confidence,
            rationale=rationale,
            details={"target_kind": hypothesis.target_kind},
            score=risk if risk else 0.3,
        )


class ChainOracle(Oracle):
    id = "oracle_chain"
    name = "Chain Oracle"
    target = "goal_value"
    description = "Estimates how much the primitive advances the current goal."
    version = "0.2.0"
    weight = 0.18

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        node = _target_node(hypothesis, context)
        tags = set(hypothesis.tags)
        goal = context.goal
        value = 0.35
        if goal == "privilege":
            if tags & {"privilege", "root", "suid", "sgid", "capabilities"}:
                value = 0.94
            elif hypothesis.target_kind in {"process", "file", "user"}:
                value = 0.44
            else:
                value = 0.24
        elif goal == "network":
            if tags & {"socket", "network", "listening", "external", "owner"}:
                value = 0.92
            elif hypothesis.target_kind in {"process", "socket"}:
                value = 0.45
            else:
                value = 0.2
        elif goal == "defense":
            if tags & {"root", "suid", "suspicious-cmdline", "world-writable", "capabilities"}:
                value = 0.88
            elif tags & {"socket", "mount"}:
                value = 0.6
            else:
                value = 0.36
        else:  # recon
            if hypothesis.action.action in {"stat", "read", "list"}:
                value = 0.72
            elif hypothesis.action.action == "write":
                value = 0.6
            else:
                value = 0.48
            if tags & {"suspicious-cmdline", "root", "suid", "world-writable", "listening", "external"}:
                value += 0.12
            if node is not None and node.kind in {"host"}:
                value -= 0.2
        value = max(0.0, min(1.0, value))
        rationale = f"goal '{goal}', action '{hypothesis.action.action}', target kind '{hypothesis.target_kind}'"
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value=round(value, 4),
            confidence=0.68,
            rationale=rationale,
            details={"goal": goal},
            score=value,
        )


class CostOracle(Oracle):
    """Architectural module: cheap atomic work vs expensive/mutating work."""

    id = "oracle_cost"
    name = "Cost Oracle"
    target = "cost_class"
    description = (
        "Classifies a primitive as cheap/atomic or expensive/mutating before it "
        "runs. Advisory only; it never blocks an action."
    )
    version = "0.1.0"
    weight = 0.10

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        action = hypothesis.action.action
        node = _target_node(hypothesis, context)
        size = 0
        if node is not None:
            try:
                size = int(node.features.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
        if action in {"stat", "hash"}:
            cost, score = "cheap", 1.0
        elif action in {"read", "write", "list"} and size <= 262_144:
            cost, score = "bounded", 0.75
        elif action == "search":
            cost, score = "bounded", 0.55
        elif action == "exec":
            cost, score = "expensive", 0.25
        else:
            cost, score = "unknown", 0.4
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value={"class": cost, "bytes": size},
            confidence=0.8,
            rationale=f"cost class '{cost}' for action '{action}'",
            details={"action": action, "size": size},
            score=score,
        )


class DeltaActivityOracle(Oracle):
    """Architectural module: score targets touched by the latest transition."""

    id = "oracle_delta_activity"
    name = "Delta Activity Oracle"
    target = "delta_activity"
    description = (
        "Scores a hypothesis higher when its target appeared or changed in the "
        "last graph delta. The transition shape comes from the persisted delta "
        "snapshot, not from a live guess."
    )
    version = "0.1.0"
    weight = 0.12

    def predict(self, hypothesis: Hypothesis, context: AnalysisContext) -> OraclePrediction:
        summary = context.graph.metadata.get("last_delta") or {}
        node = _target_node(hypothesis, context)
        target_id = node.id if node is not None else (
            hypothesis.action.target_node_id or ""
        )
        added = set(summary.get("added_ids") or [])
        changed = set(summary.get("changed_ids") or [])
        significant = bool(summary.get("significant"))
        if target_id and target_id in changed:
            state, score = "changed", 0.9
        elif target_id and target_id in added:
            state, score = "added", 0.8
        elif significant:
            state, score = "active", 0.62
        elif summary.get("id"):
            state, score = "idle", 0.35
        else:
            state, score = "unknown", 0.45
        rationale = (
            f"latest delta {summary.get('id') or 'none'} is "
            f"{'significant' if significant else 'idle'}; target is {state}"
        )
        return OraclePrediction(
            oracle_id=self.id,
            target=hypothesis.action.target,
            value={
                "state": state,
                "significant": significant,
                "delta_id": summary.get("id"),
                "summary": summary.get("summary"),
            },
            confidence=0.82 if summary.get("id") else 0.35,
            rationale=rationale,
            details={
                "target_id": target_id or None,
                "counts": summary.get("counts") or {},
            },
            score=score,
        )


def default_oracles(module_ids: set[str] | None = None) -> list[Oracle]:
    oracles: list[Oracle] = [
        ApplicabilityOracle(),
        ExitCodeOracle(),
        GraphDeltaOracle(),
        SimilarityOracle(),
        ChainOracle(),
    ]
    module_ids = module_ids or set()
    if "oracle_cost" in module_ids:
        oracles.append(CostOracle())
    if "oracle_delta_activity" in module_ids:
        oracles.append(DeltaActivityOracle())
    oracles.extend(evolved_oracles(module_ids))
    return oracles


def _target_node(hypothesis: Hypothesis, context: AnalysisContext) -> Node | None:
    if hypothesis.action.target_node_id:
        node = context.node(hypothesis.action.target_node_id)
        if node is not None:
            return node
    return None


def _policy_check(
    action: str,
    target: str,
    context: AnalysisContext,
    modifier: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    sandbox = context.sandbox
    if sandbox is not None and hasattr(sandbox, "policy_check"):
        try:
            return sandbox.policy_check(action, target, modifier)
        except Exception as exc:  # a broken policy must never allow the action
            return False, f"{type(exc).__name__}: {exc}"

    if action == "exec":
        try:
            argv = shlex.split(target)
        except ValueError as exc:
            return False, f"cannot parse command: {exc}"
        if not argv:
            return False, "empty command"
        program = argv[0].rsplit("/", 1)[-1]
        if program not in ALLOWED_EXEC_COMMANDS:
            return False, f"command not in allow-list: {program}"
        return True, f"allow-listed command with {len(argv)} argv element(s)"

    if action == "write":
        if not target:
            return False, "empty target"
        return True, "static fallback permits scratch writes; no policy object attached"

    if action not in {"read", "stat", "list"}:
        return False, f"unknown action: {action}"
    if not target:
        return False, "empty target"
    for pattern in DENIED_READ_PATTERNS:
        if _fnmatch(target, pattern):
            return False, f"denied by policy: {target}"
    if sandbox is None:
        return True, "no policy object attached; static fallback permits the path"
    try:
        sandbox.resolve_read(target)
    except SandboxError as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, f"path inside allowed roots: {target}"


def _fnmatch(value: str, pattern: str) -> bool:
    import fnmatch

    return fnmatch.fnmatch(value, pattern)


def _mode_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value:
        try:
            return int(value, 8) if value.startswith("0") else int(value)
        except ValueError:
            return None
    return None


def _classify(node: Node) -> list[dict[str, Any]]:
    classes: list[dict[str, Any]] = []

    def add(class_id: str, label: str, risk: float, evidence: dict[str, Any]) -> None:
        classes.append(
            {
                "id": class_id,
                "label": label,
                "risk": round(risk, 4),
                "evidence": evidence,
            }
        )

    features = node.features
    mode = _mode_int(features.get("mode"))
    if features.get("suid") or (mode and mode & stat_module.S_ISUID):
        add("suid_binary", "SUID binary", 0.86, {"mode": features.get("mode"), "path": features.get("path")})
    if features.get("sgid") or (mode and mode & stat_module.S_ISGID):
        add("sgid_binary", "SGID binary", 0.62, {"mode": features.get("mode"), "path": features.get("path")})
    if mode and mode & 0o002 and not features.get("is_dir"):
        add("world_writable", "World-writable object", 0.74, {"mode": features.get("mode"), "path": features.get("path")})

    if node.kind == "process":
        if features.get("uid") == 0:
            add("root_process", "Root-owned process", 0.8, {"pid": features.get("pid"), "comm": features.get("comm")})
        if features.get("seccomp") in {0, "0"}:
            add("no_seccomp", "Seccomp filter absent", 0.55, {"pid": features.get("pid")})
        cmdline = features.get("cmdline")
        text = " ".join(str(item) for item in cmdline) if isinstance(cmdline, list) else str(cmdline or "")
        suspicious = [token for token in ("/dev/tcp/", "base64", "curl", "wget", "nc ", "ncat", "socat", "python -c", "bash -i") if token in text.lower()]
        if suspicious:
            add(
                "suspicious_cmdline",
                "Suspicious command line",
                0.82,
                {"pid": features.get("pid"), "tokens": suspicious},
            )
        comm = str(features.get("comm") or "").lower()
        if comm in {"sshd", "sudo", "systemd", "cron", "crond", "docker", "containerd", "login"}:
            add("service_process", "Known service process", 0.32, {"comm": comm})
        exe = str(features.get("exe") or "")
        if "(deleted)" in exe:
            add("deleted_binary", "Running deleted binary", 0.77, {"exe": exe})

    if node.kind == "socket":
        state = str(features.get("state") or "").upper()
        if state == "LISTEN":
            add("listening_socket", "Listening socket", 0.7, {"local": features.get("local"), "protocol": features.get("protocol")})
        remote = str(features.get("remote") or "").strip().lower()
        if remote and remote.rsplit(":", 1)[0].strip("0:") not in {"", "0"}:
            add("external_connection", "External connection", 0.52, {"remote": features.get("remote")})
        if features.get("protocol") == "unix":
            add("unix_socket", "Unix domain socket", 0.25, {"local": features.get("local")})

    path = str(features.get("path") or node.label or "")
    if any(path.startswith(prefix) for prefix in ("/etc/", "/root/", "/.ssh/", "/proc/sys/")):
        add("sensitive_path", "Sensitive path", 0.68, {"path": path})

    if node.kind == "mount":
        options = features.get("options") or []
        if isinstance(options, list) and "nosuid" not in options:
            add("mount_without_nosuid", "Mount without nosuid", 0.38, {"target": features.get("target")})
        if isinstance(options, list) and "noexec" not in options:
            add("mount_without_noexec", "Mount without noexec", 0.3, {"target": features.get("target")})

    if node.kind == "user" and features.get("uid") == 0:
        add("root_user", "Root user", 0.72, {"uid": 0})

    return classes

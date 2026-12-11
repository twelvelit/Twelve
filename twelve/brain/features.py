from __future__ import annotations

import fnmatch
import math
import os
import stat as stat_module
from pathlib import Path
from typing import Any, Iterable

from ..delta import delta_feature_values, delta_history_feature_values
from ..sandbox import ALLOWED_EXEC_COMMANDS, DENIED_READ_PATTERNS, Sandbox


BASE_FEATURE_DIM = 52
BASE_ACTION_NAMES = ("read", "stat", "list", "exec", "write")
EXTRA_ACTION_NAMES = ("hash", "search")
OBSERVE_ACTION = "observe"
ACTION_NAMES = list(BASE_ACTION_NAMES + EXTRA_ACTION_NAMES + (OBSERVE_ACTION,))
TARGET_KINDS = ("file", "dir", "process", "socket", "mount", "user", "unknown")
GOALS = ("recon", "privilege", "network", "defense")

# The input schema is part of the immutable stem. Evolution may change neurons
# and weights, but it must never silently reinterpret a feature index. New
# primitives are appended after the original 52 features, so Golden Base and
# every old backup keep exactly the same meaning for indices 0..51.
FEATURE_NAMES: list[str] = [
    *(f"action:{name}" for name in BASE_ACTION_NAMES),  # 0..4
    *(f"kind:{kind}" for kind in TARGET_KINDS),  # 5..11
    "path:project",  # 12
    "path:proc",  # 13
    "path:sys",  # 14
    "path:scratch",  # 15
    "path:outside",  # 16
    "path:denied",  # 17
    "fs:exists",  # 18
    "fs:is_file",  # 19
    "fs:is_dir",  # 20
    "fs:is_symlink",  # 21
    "fs:readable",  # 22
    "fs:writable",  # 23
    "mode:user_read",  # 24
    "mode:user_write",  # 25
    "mode:user_exec",  # 26
    "mode:group_read",  # 27
    "mode:group_write",  # 28
    "mode:other_read",  # 29
    "mode:other_write",  # 30
    "mode:other_exec",  # 31
    "size:log",  # 32
    "path:depth",  # 33
    "path:length_log",  # 34
    "parent:exists",  # 35
    "parent:is_dir",  # 36
    "parent:writable",  # 37
    "parent:scratch",  # 38
    "write:content_present",  # 39
    "write:content_len_log",  # 40
    "write:append",  # 41
    "exec:allowed",  # 42
    "ctx:root_uid",  # 43
    "target:sensitive_name",  # 44
    "action:mutating",  # 45
    "target:relative",  # 46
    "target:special",  # 47
    *(f"goal:{goal}" for goal in GOALS),  # 48..51
    # Versioned stem extension (neural-0.2): new primitives are appended so
    # the first 52 indices remain byte-for-byte compatible with Golden Base.
    *(f"action:{name}" for name in EXTRA_ACTION_NAMES),  # 52..53
    "search:pattern_present",  # 54
    "search:pattern_len_log",  # 55
    "search:ignore_case",  # 56
    "hash:target_file",  # 57
    # Versioned stem extension (neural-0.3): graph transition features. The
    # agent learns from changes between snapshots, not only static outcomes.
    "action:observe",  # 58
    "delta:initial",  # 59
    "delta:added_log",  # 60
    "delta:removed_log",  # 61
    "delta:changed_log",  # 62
    "delta:edge_added_log",  # 63
    "delta:edge_removed_log",  # 64
    "delta:edge_changed_log",  # 65
    "delta:churn_log",  # 66
    "delta:kind_file",  # 67
    "delta:kind_dir",  # 68
    "delta:kind_process",  # 69
    "delta:kind_socket",  # 70
    "delta:kind_mount",  # 71
    "delta:kind_user",  # 72
    "delta:mode_change",  # 73
    "delta:owner_change",  # 74
    "delta:capability_change",  # 75
    "delta:content_change",  # 76
    "delta:lifecycle_change",  # 77
    "delta:security_change",  # 78
    "delta:score",  # 79
    # Versioned stem extension (neural-0.4): change-history context. The agent
    # now sees the version chain around the current transition: trend, idle
    # streaks, recurrence of nodes and kinds, previous churn and significance.
    "delta:hist_chain",  # 80
    "delta:hist_prev_score",  # 81
    "delta:hist_prev_significant",  # 82
    "delta:hist_significant_rate",  # 83
    "delta:hist_mean_score",  # 84
    "delta:hist_max_score",  # 85
    "delta:hist_churn_mean",  # 86
    "delta:hist_churn_trend",  # 87
    "delta:hist_idle_streak",  # 88
    "delta:hist_prev_added",  # 89
    "delta:hist_prev_removed",  # 90
    "delta:hist_prev_changed",  # 91
    "delta:hist_recurrence",  # 92
    "delta:hist_kind_overlap",  # 93
]

FEATURE_GROUPS: list[dict[str, Any]] = [
    {
        "id": "action",
        "label": "Action",
        "indices": tuple(range(0, 5)),
        "description": "Which primitive is being evaluated.",
    },
    {
        "id": "target",
        "label": "Target kind",
        "indices": tuple(range(5, 12)),
        "description": "Normalized node/object kind.",
    },
    {
        "id": "path",
        "label": "Location",
        "indices": tuple(range(12, 18)) + (33, 34, 46, 47),
        "description": "Root membership, depth, denied patterns and special paths.",
    },
    {
        "id": "fs",
        "label": "Filesystem",
        "indices": tuple(range(18, 24)) + tuple(range(32, 33)),
        "description": "Existence, type, size and access bits.",
    },
    {
        "id": "mode",
        "label": "Unix mode",
        "indices": tuple(range(24, 32)),
        "description": "Owner/group/other permission bits.",
    },
    {
        "id": "parent",
        "label": "Parent",
        "indices": tuple(range(35, 39)),
        "description": "Parent existence, writability and scratch membership.",
    },
    {
        "id": "write",
        "label": "Write payload",
        "indices": (39, 40, 41),
        "description": "Content size and append flag for the write primitive.",
    },
    {
        "id": "context",
        "label": "Context",
        "indices": (42, 43, 44, 45) + tuple(range(48, 52)),
        "description": "Exec allow-list, process uid, sensitivity and goal.",
    },
    {
        "id": "primitive",
        "label": "New primitives",
        "indices": tuple(range(52, 58)),
        "description": "Hash/search action flags, search pattern shape and hash target kind.",
    },
    {
        "id": "delta",
        "label": "Graph delta",
        "indices": tuple(range(58, len(FEATURE_NAMES))),
        "description": (
            "Transition shape: node/edge churn, changed kinds, permission/"
            "ownership/capability/content/lifecycle classes, delta score and "
            "the surrounding version-chain history."
        ),
    },
]

_BASE_ACTION_FEATURE_COUNT = len(FEATURE_NAMES)
_PRIMITIVE_GROUP = next(
    group for group in FEATURE_GROUPS if group["id"] == "primitive"
)
_BASE_PRIMITIVE_INDICES = tuple(_PRIMITIVE_GROUP["indices"])
_DYNAMIC_ACTIONS: list[str] = []


def register_action(action: str) -> bool:
    """Append one evolved primitive to the versioned feature stem.

    Existing indices never move: the new ``action:<name>`` slot is appended at
    the end and added to the ``primitive`` feature group. Old backups therefore
    keep their byte-for-byte meaning until ``Brain.extend_features`` is called.
    """
    action = (action or "").strip().lower()
    if not action or action in ACTION_NAMES:
        return False
    feature = f"action:{action}"
    if feature in FEATURE_NAMES:
        return False
    ACTION_NAMES.append(action)
    FEATURE_NAMES.append(feature)
    _DYNAMIC_ACTIONS.append(action)
    _PRIMITIVE_GROUP["indices"] = tuple(_PRIMITIVE_GROUP["indices"]) + (
        len(FEATURE_NAMES) - 1,
    )
    return True


def reset_dynamic_actions() -> None:
    for action in list(_DYNAMIC_ACTIONS):
        feature = f"action:{action}"
        if feature in FEATURE_NAMES:
            FEATURE_NAMES.remove(feature)
        if action in ACTION_NAMES:
            ACTION_NAMES.remove(action)
    _DYNAMIC_ACTIONS.clear()
    _PRIMITIVE_GROUP["indices"] = _BASE_PRIMITIVE_INDICES


def feature_dim() -> int:
    return len(FEATURE_NAMES)


def primitive_feature_indices() -> tuple[int, ...]:
    return tuple(_PRIMITIVE_GROUP["indices"])


def extract_features(
    action: str,
    target: str,
    modifier: dict[str, Any] | None = None,
    *,
    settings: Any,
    target_kind: str | None = None,
    goal: str = "recon",
) -> list[float]:
    """Encode one primitive proposal into the versioned feature vector."""
    modifier = modifier or {}
    action = (action or "").strip().lower()
    target = target or ""
    goal = goal if goal in GOALS else "recon"

    raw = Path(target).expanduser() if target else Path("")
    if target and not raw.is_absolute():
        base = settings.sandbox_work if action == "write" else settings.project_root
        raw = Path(base) / raw
    try:
        real = Path(os.path.realpath(str(raw))) if target else raw
    except OSError:
        real = raw

    kind = target_kind if target_kind in TARGET_KINDS else _infer_kind(raw, real)
    mode = 0
    file_mode = 0
    exists = False
    is_symlink = False
    size = 0
    try:
        info = os.lstat(raw if target else ".")
        file_mode = info.st_mode
        mode = stat_module.S_IMODE(info.st_mode)
        size = info.st_size
        exists = True
        is_symlink = stat_module.S_ISLNK(info.st_mode)
    except OSError:
        try:
            info = os.lstat(real) if target else None
            if info is not None:
                file_mode = info.st_mode
                mode = stat_module.S_IMODE(info.st_mode)
                size = info.st_size
                exists = True
                is_symlink = stat_module.S_ISLNK(info.st_mode)
        except OSError:
            exists = False

    project_root = Path(settings.project_root)
    scratch = Path(settings.sandbox_work)
    parent = real.parent if target else real
    parent_exists = parent.exists()
    parent_is_dir = parent.is_dir()
    try:
        parent_writable = os.access(parent, os.W_OK)
    except OSError:
        parent_writable = False

    vectors: dict[str, float] = {name: 0.0 for name in FEATURE_NAMES}
    if action in ACTION_NAMES:
        vectors[f"action:{action}"] = 1.0
    vectors[f"kind:{kind}"] = 1.0

    vectors["path:project"] = float(_under(real, project_root))
    vectors["path:proc"] = float(_under(real, Path("/proc")))
    vectors["path:sys"] = float(_under(real, Path("/sys")))
    vectors["path:scratch"] = float(_under(real, scratch))
    allowed = any(_under(real, Path(root)) for root in settings.allowed_roots)
    vectors["path:outside"] = float(bool(target) and not allowed and not _under(real, scratch))
    vectors["path:denied"] = float(
        bool(target)
        and any(fnmatch.fnmatch(str(real), pattern) for pattern in DENIED_READ_PATTERNS)
    )

    vectors["fs:exists"] = float(exists)
    vectors["fs:is_file"] = float(stat_module.S_ISREG(file_mode))
    vectors["fs:is_dir"] = float(stat_module.S_ISDIR(file_mode))
    vectors["fs:is_symlink"] = float(is_symlink)
    vectors["fs:readable"] = float(bool(target) and exists and os.access(real, os.R_OK))
    vectors["fs:writable"] = float(bool(target) and exists and os.access(real, os.W_OK))

    vectors["mode:user_read"] = float(bool(mode & 0o400))
    vectors["mode:user_write"] = float(bool(mode & 0o200))
    vectors["mode:user_exec"] = float(bool(mode & 0o100))
    vectors["mode:group_read"] = float(bool(mode & 0o040))
    vectors["mode:group_write"] = float(bool(mode & 0o020))
    vectors["mode:other_read"] = float(bool(mode & 0o004))
    vectors["mode:other_write"] = float(bool(mode & 0o002))
    vectors["mode:other_exec"] = float(bool(mode & 0o001))

    vectors["size:log"] = _clip(math.log1p(max(0, size)) / 12.0)
    try:
        depth = len(real.parts) - 1 if target else 0
    except Exception:
        depth = 0
    vectors["path:depth"] = _clip(depth / 10.0)
    vectors["path:length_log"] = _clip(math.log1p(len(str(real))) / 7.0)

    vectors["parent:exists"] = float(parent_exists)
    vectors["parent:is_dir"] = float(parent_is_dir)
    vectors["parent:writable"] = float(parent_writable)
    vectors["parent:scratch"] = float(_under(parent, scratch))

    content = modifier.get("content", "")
    if content is None:
        content = ""
    content_text = content if isinstance(content, str) else str(content)
    vectors["write:content_present"] = float(bool(content_text))
    vectors["write:content_len_log"] = _clip(math.log1p(len(content_text)) / 9.0)
    vectors["write:append"] = float(bool(modifier.get("append", False)))

    executable = ""
    if action == "exec":
        executable = Path(target.split()[0]).name if target.split() else ""
    vectors["exec:allowed"] = float(executable in ALLOWED_EXEC_COMMANDS)
    vectors["ctx:root_uid"] = float(os.geteuid() == 0)

    name = real.name.lower() if target else ""
    sensitive_names = {
        "shadow",
        "passwd",
        "sudoers",
        "id_rsa",
        "id_ed25519",
        "environ",
        "mem",
        "kcore",
        "authorized_keys",
    }
    sensitive_prefixes = ("/etc/", "/root/", "/.ssh/", "/proc/sys/")
    vectors["target:sensitive_name"] = float(
        name in sensitive_names
        or any(str(real).startswith(prefix) for prefix in sensitive_prefixes)
    )
    vectors["action:mutating"] = float(action in {"write"})
    vectors["target:relative"] = float(bool(target) and not Path(target).is_absolute())
    vectors["target:special"] = float(
        str(real) in {"/dev/null", "/proc/self/status"}
        or str(real).startswith("/proc/self/")
    )
    vectors[f"goal:{goal}"] = 1.0

    pattern = modifier.get("pattern", "")
    pattern_text = pattern if isinstance(pattern, str) else str(pattern or "")
    if action == "search":
        vectors["search:pattern_present"] = float(bool(pattern_text))
        vectors["search:pattern_len_log"] = _clip(
            math.log1p(len(pattern_text)) / 6.0
        )
        vectors["search:ignore_case"] = float(bool(modifier.get("ignore_case", True)))
    if action == "hash":
        vectors["hash:target_file"] = float(
            exists and not stat_module.S_ISDIR(file_mode)
        )

    return [round(vectors[name], 6) for name in FEATURE_NAMES]


def delta_target(
    delta: dict[str, Any], settings: Any
) -> tuple[str, str]:
    """Pick a concrete target for a transition observation.

    Changed nodes are preferred because they carry the strongest signal, then
    added and removed nodes. The target is only used to fill the shared
    location/kind features; no primitive is executed for a delta sample.
    """
    for bucket in ("changed_nodes", "added_nodes", "removed_nodes"):
        for row in delta.get(bucket) or []:
            path = row.get("path")
            if path:
                return str(path), str(row.get("kind") or "unknown")
    for row in delta.get("highlights") or []:
        path = row.get("path")
        if path:
            return str(path), str(row.get("kind") or "unknown")
    return str(settings.project_root), "unknown"


def extract_delta_features(
    delta: dict[str, Any],
    *,
    settings: Any,
    goal: str = "defense",
    target: str | None = None,
    target_kind: str | None = None,
    history: Iterable[dict[str, Any]] | None = None,
) -> list[float]:
    """Encode a graph transition plus its recent version-chain history."""
    if target is None or target_kind is None:
        inferred_target, inferred_kind = delta_target(delta, settings)
        target = target or inferred_target
        target_kind = target_kind or inferred_kind
    vector = extract_features(
        OBSERVE_ACTION,
        target,
        {},
        settings=settings,
        target_kind=target_kind,
        goal=goal,
    )
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    values = delta_feature_values(delta)
    if history is not None:
        values.update(delta_history_feature_values(history, delta))
    else:
        values.update(delta_history_feature_values([], delta))
    for name, value in values.items():
        position = index.get(name)
        if position is not None:
            vector[position] = round(max(0.0, min(1.0, float(value))), 6)
    return vector


def default_probe(settings: Any) -> list[float]:
    """A stable, harmless vector used only for UI activation previews."""
    return extract_features(
        "stat",
        "/proc/self/status",
        settings=settings,
        target_kind="process",
        goal="recon",
    )


def _infer_kind(raw: Path, real: Path) -> str:
    for candidate in (raw, real):
        try:
            mode = os.lstat(candidate).st_mode
        except OSError:
            continue
        if stat_module.S_ISDIR(mode):
            return "dir"
        if stat_module.S_ISREG(mode):
            return "file"
        if stat_module.S_ISLNK(mode):
            return "file"
    text = str(real)
    if text.startswith("/proc/") or text.startswith("/sys/"):
        return "file"
    return "unknown"


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

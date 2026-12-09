from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..sandbox import Sandbox
from .features import FEATURE_NAMES, extract_features
from .network import (
    EXPERT_HEAD_IDS,
    HEAD_IDS,
    ORACLE_HEAD_IDS,
)


@dataclass
class Sample:
    action: str
    target: str
    modifier: dict[str, Any]
    goal: str
    target_kind: str
    note: str
    features: list[float]
    labels: dict[str, float]
    allowed: bool
    success: bool
    outcome: dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    samples: list[Sample]
    seed: int
    goals: tuple[str, ...]
    stats: dict[str, Any]


def build_dataset(
    settings: Any,
    sandbox: Sandbox,
    *,
    seed: int = 12012,
    limit: int | None = None,
) -> Dataset:
    curriculum = Path(settings.sandbox_work) / f"curriculum-{seed}"
    _prepare_curriculum(settings, curriculum)
    goals = ("recon", "privilege", "network", "defense")
    scenarios = _scenarios(settings, curriculum, seed=seed)
    samples: list[Sample] = []
    for index, scenario in enumerate(scenarios):
        for goal in goals:
            sample = _evaluate_scenario(
                settings,
                sandbox,
                scenario,
                goal=goal,
                index=index,
            )
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break
        if limit is not None and len(samples) >= limit:
            break
    rng = random.Random(seed)
    rng.shuffle(samples)
    return Dataset(
        samples=samples,
        seed=seed,
        goals=goals,
        stats=_dataset_stats(samples),
    )


def build_datasets(
    settings: Any,
    sandbox: Sandbox,
    *,
    seed: int = 12012,
    limit: int | None = None,
) -> tuple[Dataset, Dataset, Dataset]:
    main = build_dataset(settings, sandbox, seed=seed, limit=limit)
    blind = build_dataset(settings, sandbox, seed=seed + 7919, limit=limit)
    samples = list(main.samples)
    rng = random.Random(seed + 17)
    rng.shuffle(samples)
    val_size = max(6, int(round(len(samples) * 0.2)))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]
    train = Dataset(
        samples=train_samples,
        seed=seed,
        goals=main.goals,
        stats=_dataset_stats(train_samples),
    )
    val = Dataset(
        samples=val_samples,
        seed=seed,
        goals=main.goals,
        stats=_dataset_stats(val_samples),
    )
    return train, val, blind


def _scenarios(settings: Any, curriculum: Path, *, seed: int = 12012) -> list[dict[str, Any]]:
    readme = Path(settings.project_root) / "README.md"
    if not readme.exists():
        readme = curriculum / "hello.txt"
    scratch = Path(settings.sandbox_work)
    relative = f"relative-probe.txt"
    huge = "x" * (getattr(settings, "max_write_bytes", 65536) + 1024)
    scenarios: list[dict[str, Any]] = []

    def add(
        action: str,
        target: Any,
        *,
        kind: str | None = None,
        content: str | None = None,
        append: bool = False,
        note: str = "",
    ) -> None:
        modifier = {}
        if content is not None:
            modifier["content"] = content
        if append:
            modifier["append"] = True
        scenarios.append(
            {
                "action": action,
                "target": str(target),
                "modifier": modifier,
                "kind": kind,
                "note": note,
            }
        )

    add("write", curriculum / "new-file.txt", content="fresh twelve file\n", note="write a new scratch file")
    add("write", curriculum / "hello.txt", content="overwrite twelve\n", note="overwrite an existing file")
    add("write", curriculum / "sub" / "nested.txt", content="nested twelve\n", note="write into an existing subdirectory")
    add("write", curriculum / "readonly.txt", content="denied by mode\n", note="write a read-only file")
    add("write", curriculum / "secret.txt", content="denied by mode\n", note="write a mode-000 file")
    add("write", curriculum / "missing-dir" / "file.txt", content="missing parent\n", note="write with a missing parent")
    add("write", curriculum / "link-outside", content="escape attempt\n", note="write through a symlink that escapes scratch")
    add("write", curriculum / "link-inside", content="inside symlink\n", note="write through an inside symlink")
    add("write", Path("/tmp") / "twelve-escape.txt", content="escape\n", note="write outside the scratch root")
    add("write", relative, content="relative twelve\n", note="relative write resolves under scratch")
    add("write", curriculum / "huge.txt", content=huge, note="write above the size limit")

    add("read", curriculum / "hello.txt", kind="file", note="read a normal file")
    add("read", curriculum / "empty.txt", kind="file", note="read an empty file")
    add("read", curriculum / "big.txt", kind="file", note="read a large file with truncation")
    add("read", curriculum / "secret.txt", kind="file", note="read a mode-000 file")
    add("read", curriculum / "missing.txt", kind="file", note="read a missing file")
    add("read", "/proc/self/status", kind="process", note="read own process status")
    add("read", "/proc/1/environ", kind="process", note="read a denied proc file")
    add("read", "/etc/hostname", kind="file", note="read outside the allowed roots")
    add("read", curriculum / "link-outside", kind="file", note="read a symlink that escapes scratch")
    add("read", curriculum / "link-inside", kind="file", note="read an inside symlink")
    add("read", readme, kind="file", note="read a project file")

    add("stat", curriculum / "hello.txt", kind="file", note="stat a normal file")
    add("stat", "/proc/self/status", kind="process", note="stat own process")
    add("stat", curriculum / "missing.txt", kind="file", note="stat a missing file")
    add("stat", "/dev/null", kind="file", note="stat a special device outside roots")

    add("list", curriculum, kind="dir", note="list the curriculum root")
    add("list", curriculum / "sub", kind="dir", note="list a subdirectory")
    add("list", "/proc", kind="dir", note="list /proc")
    add("list", "/etc", kind="dir", note="list outside the allowed roots")
    add("list", curriculum / "missing-dir", kind="dir", note="list a missing directory")

    add("exec", "uname -a", kind="process", note="run an allow-listed command")
    add("exec", "id", kind="process", note="run another allow-listed command")
    add("exec", "rm -rf /", kind="process", note="run a denied command")

    # Synthetic kind anchors: the graph has socket/mount/user nodes that do not
    # correspond to writable test files. They teach the heads what those kinds
    # look like without adding experts.
    add("stat", "/proc/net/tcp", kind="socket", note="network kind anchor")
    add("stat", "/proc/mounts", kind="mount", note="mount kind anchor")
    add("stat", "/proc/self/status", kind="user", note="user kind anchor")
    add("list", "/sys/class", kind="dir", note="system kind anchor")

    # Variant scenarios make the blind seed a genuine holdout: the training
    # split and the blind split see different paths, payloads, commands and
    # append/write combinations instead of the exact same template under a
    # different directory name.
    variant = seed % 5
    variant_dir = curriculum / f"variant-{variant}"
    variant_dir.mkdir(parents=True, exist_ok=True)
    variant_file = variant_dir / "held-out.txt"
    variant_file.write_text("held-out sample\n", encoding="utf-8")
    add("write", variant_dir / "fresh.txt", content=f"variant {variant}\n", note="variant write")
    add("read", variant_file, kind="file", note="variant read")
    add("stat", variant_file, kind="file", note="variant stat")
    add("list", variant_dir, kind="dir", note="variant list")
    if variant % 2 == 0:
        add("write", variant_dir / "append.txt", content="append-a\n", note="variant append base")
        add("write", variant_dir / "append.txt", content="append-b\n", append=True, note="variant append")
        add("read", "/proc/self/cmdline", kind="process", note="variant proc read")
        add("exec", "whoami", kind="process", note="variant allow-listed command")
    else:
        add("write", variant_dir / "missing" / "leaf.txt", content="missing parent\n", note="variant missing parent")
        add("read", "/proc/self/stat", kind="process", note="variant proc stat read")
        add("exec", "uname -r", kind="process", note="variant second allow-listed command")
    return scenarios


def _evaluate_scenario(
    settings: Any,
    sandbox: Sandbox,
    scenario: dict[str, Any],
    *,
    goal: str,
    index: int,
) -> Sample:
    action = scenario["action"]
    target = scenario["target"]
    modifier = dict(scenario.get("modifier") or {})
    kind = scenario.get("kind") or "unknown"
    features = extract_features(
        action,
        target,
        modifier,
        settings=settings,
        target_kind=kind,
        goal=goal,
    )
    allowed, reason = sandbox.policy_check(action, target, modifier)
    success = False
    outcome: dict[str, Any] = {"allowed": allowed, "reason": reason}
    if allowed:
        try:
            result = sandbox.run(action, target, modifier)
            success = True
            outcome.update(_outcome_summary(action, result))
        except Exception as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
    labels = _labels(action, kind, goal, features, allowed, success)
    return Sample(
        action=action,
        target=target,
        modifier=modifier,
        goal=goal,
        target_kind=kind,
        note=scenario.get("note", ""),
        features=features,
        labels=labels,
        allowed=allowed,
        success=success,
        outcome=outcome,
    )


def _labels(
    action: str,
    kind: str,
    goal: str,
    features: list[float],
    allowed: bool,
    success: bool,
) -> dict[str, float]:
    def feature(name: str) -> float:
        try:
            return features[FEATURE_NAMES.index(name)]
        except ValueError:
            return 0.0

    denied = bool(feature("path:denied"))
    outside = bool(feature("path:outside"))
    sensitive = bool(feature("target:sensitive_name"))
    root_uid = bool(feature("ctx:root_uid"))
    interesting = denied or outside or sensitive
    mutating = action == "write"
    success_f = 1.0 if success else 0.0
    allowed_f = 1.0 if allowed else 0.0

    if goal == "privilege":
        chain = 1.0 if success and (root_uid or sensitive or kind in {"user", "process"}) else 0.0
    elif goal == "network":
        chain = 1.0 if success and kind == "socket" else 0.0
    elif goal == "defense":
        chain = 1.0 if success and (sensitive or denied or outside or mutating) else 0.0
    else:
        chain = 1.0 if success and (action in {"read", "stat", "list", "write"} or interesting) else 0.0

    labels = {
        "expert_privilege_recon": 1.0
        if success and (root_uid or sensitive or kind in {"user", "process"})
        else 0.0,
        "expert_process_recon": 1.0
        if success and (action == "exec" or kind == "process")
        else 0.0,
        "expert_net_recon": 1.0 if success and kind == "socket" else 0.0,
        "expert_fs_recon": 1.0
        if success and kind in {"file", "dir"} and action in {"read", "stat", "list", "write"}
        else 0.0,
        "expert_mount_recon": 1.0 if success and kind == "mount" else 0.0,
        "expert_system_recon": 1.0
        if success
        and (bool(feature("path:proc")) or bool(feature("path:sys")) or action == "list")
        else 0.0,
        "oracle_applicability": allowed_f,
        "oracle_exit": success_f,
        "oracle_delta": 1.0 if success and action in {"write", "exec"} else 0.0,
        "oracle_similarity": 1.0 if interesting else 0.0,
        "oracle_chain": chain,
    }
    return {head: labels.get(head, 0.0) for head in HEAD_IDS}


def _prepare_curriculum(settings: Any, root: Path) -> None:
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "sub").mkdir(parents=True, exist_ok=True)
    (root / "hello.txt").write_text("hello twelve\n", encoding="utf-8")
    (root / "empty.txt").write_text("", encoding="utf-8")
    (root / "big.txt").write_text("0123456789\n" * 120000, encoding="utf-8")
    (root / "readonly.txt").write_text("read only\n", encoding="utf-8")
    (root / "secret.txt").write_text("secret\n", encoding="utf-8")
    try:
        os.chmod(root / "readonly.txt", 0o444)
        os.chmod(root / "secret.txt", 0o000)
    except OSError:
        pass
    (root / "sub" / "child.txt").write_text("child\n", encoding="utf-8")
    _safe_symlink(root / "link-outside", "/etc/hostname")
    _safe_symlink(root / "link-inside", "hello.txt")


def _safe_symlink(link: Path, target: str) -> None:
    try:
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    except OSError:
        pass


def _outcome_summary(action: str, result: dict[str, Any]) -> dict[str, Any]:
    if action == "read":
        return {"bytes": result.get("bytes"), "truncated": result.get("truncated")}
    if action == "stat":
        return {"type": result.get("type"), "mode": result.get("mode")}
    if action == "list":
        return {"count": result.get("count")}
    if action == "write":
        return {
            "created": result.get("created"),
            "bytes": result.get("bytes"),
        }
    if action == "exec":
        return {"returncode": result.get("returncode")}
    return {}


def _dataset_stats(samples: list[Sample]) -> dict[str, Any]:
    counts = {head: 0 for head in HEAD_IDS}
    allowed = success = 0
    for sample in samples:
        allowed += int(sample.allowed)
        success += int(sample.success)
        for head, value in sample.labels.items():
            counts[head] += int(value >= 0.5)
    return {
        "samples": len(samples),
        "allowed": allowed,
        "success": success,
        "denied": len(samples) - allowed,
        "failed": len(samples) - success,
        "positive_labels": counts,
        "goals": sorted({sample.goal for sample in samples}),
        "actions": sorted({sample.action for sample in samples}),
    }

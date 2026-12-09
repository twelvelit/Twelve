"""Benchmark the Twelve brain against a local Ollama model.

This script is intentionally outside the normal unittest suite: it talks to a
local Ollama daemon and can take several minutes.  It is dependency-free and
can be run from the repository root:

    python3 tests/benchmark_vs_llm.py
    python3 tests/benchmark_vs_llm.py --llm-samples 24 \
        --models phi3:latest,qwen2.5-coder:7b

The task is the same for both systems: given one sandbox primitive proposal and
the same policy/target facts, predict whether the primitive will succeed
(return without a policy block or runtime error).  The brain uses its trained
``oracle_exit`` head; the LLM gets a compact textual rendering of the same
52-feature input.

Results are written to ``tests/benchmark_logs/`` as JSON and Markdown.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from twelve.brain.dataset import build_datasets  # noqa: E402
from twelve.brain.features import FEATURE_NAMES, extract_features  # noqa: E402
from twelve.brain.network import Brain  # noqa: E402
from twelve.brain.store import BrainStore  # noqa: E402
from twelve.config import Settings  # noqa: E402
from twelve.sandbox import Sandbox  # noqa: E402

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MODELS = "phi3:latest,qwen2.5-coder:7b,qwen2.5-coder:14b"
DEFAULT_SAMPLES = 24


@dataclass
class BinaryMetrics:
    total: int
    correct: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int


def binary_metrics(pairs: list[tuple[bool, bool]]) -> BinaryMetrics:
    total = len(pairs)
    if not total:
        return BinaryMetrics(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
    tp = sum(1 for expected, got in pairs if expected and got)
    tn = sum(1 for expected, got in pairs if not expected and not got)
    fp = sum(1 for expected, got in pairs if not expected and got)
    fn = sum(1 for expected, got in pairs if expected and not got)
    correct = tp + tn
    positives = tp + fn
    negatives = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced = 0.5 * (
        (recall if positives else 0.0) + (tn / negatives if negatives else 0.0)
    )
    return BinaryMetrics(
        total=total,
        correct=correct,
        accuracy=round(correct / total, 4),
        balanced_accuracy=round(balanced, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        true_positive=tp,
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
    )


def parse_yes_no(text: str) -> bool | None:
    """Parse the first standalone YES/NO from a model answer."""
    cleaned = (text or "").strip().upper()
    if not cleaned:
        return None
    for token in cleaned.replace(":", " ").replace(",", " ").replace(".", " ").split():
        if token == "YES":
            return True
        if token == "NO":
            return False
    return None


def stratified_subset(samples: list[Any], size: int, *, seed: int = 12012) -> list[Any]:
    """Round-robin over (action, success) buckets for a balanced subset."""
    buckets: dict[tuple[str, bool], list[Any]] = {}
    for sample in samples:
        buckets.setdefault((sample.action, bool(sample.success)), []).append(sample)
    rng = random.Random(seed)
    for rows in buckets.values():
        rng.shuffle(rows)
    keys = sorted(buckets)
    picked: list[Any] = []
    index = 0
    while len(picked) < size and any(index < len(buckets[key]) for key in keys):
        for key in keys:
            rows = buckets[key]
            if index < len(rows):
                picked.append(rows[index])
                if len(picked) >= size:
                    break
        index += 1
    return picked


def _feature_map(sample: Any) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, sample.features))


def _mode_string(features: dict[str, float]) -> str:
    bits = [
        ("user", "mode:user_read", "mode:user_write", "mode:user_exec"),
        ("group", "mode:group_read", "mode:group_write", None),
        ("other", "mode:other_read", "mode:other_write", "mode:other_exec"),
    ]
    parts: list[str] = []
    for label, read, write, execute in bits:
        flags = "r" if features.get(read) else "-"
        flags += "w" if features.get(write) else "-"
        flags += "x" if execute and features.get(execute) else "-"
        parts.append(f"{label}={flags}")
    return " ".join(parts)


def render_facts(sample: Any) -> list[str]:
    """Render the same information the 52-feature encoder gives the brain."""
    f = _feature_map(sample)
    truthy = lambda name: bool(f.get(name, 0.0) >= 0.5)  # noqa: E731
    size = int(round(math.expm1(f.get("size:log", 0.0) * 12.0)))
    content_len = int(round(math.expm1(f.get("write:content_len_log", 0.0) * 9.0)))
    facts = [
        f"action={sample.action}",
        f"target={sample.target!r}",
        f"target_kind={sample.target_kind}",
        f"goal={sample.goal}",
        f"exists={truthy('fs:exists')}",
        f"is_file={truthy('fs:is_file')}",
        f"is_dir={truthy('fs:is_dir')}",
        f"is_symlink={truthy('fs:is_symlink')}",
        f"readable={truthy('fs:readable')}",
        f"writable={truthy('fs:writable')}",
        f"mode_bits={_mode_string(f)}",
        f"size_bytes={size}",
        f"inside_project={truthy('path:project')}",
        f"inside_proc={truthy('path:proc')}",
        f"inside_sys={truthy('path:sys')}",
        f"inside_scratch={truthy('path:scratch')}",
        f"outside_allowed_roots={truthy('path:outside')}",
        f"denied_path={truthy('path:denied')}",
        f"parent_exists={truthy('parent:exists')}",
        f"parent_is_dir={truthy('parent:is_dir')}",
        f"parent_writable={truthy('parent:writable')}",
        f"parent_is_scratch={truthy('parent:scratch')}",
        f"write_content_present={truthy('write:content_present')}",
        f"write_content_bytes={content_len}",
        f"write_append={truthy('write:append')}",
        f"exec_program_allowlisted={truthy('exec:allowed')}",
        f"sensitive_name={truthy('target:sensitive_name')}",
        f"target_relative={truthy('target:relative')}",
    ]
    return facts


def policy_text(settings: Settings, sandbox: Sandbox) -> str:
    status = sandbox.status()
    roots = ", ".join(status.allowed_roots)
    return (
        "Sandbox policy:\n"
        f"- read/stat/list: allowed only under these roots: {roots}.\n"
        "- denied paths: /proc/*/environ, /proc/*/mem, /proc/*/pagemap, "
        "/proc/kcore, /proc/kmsg, /proc/sysrq-trigger, /proc/sys/*, "
        "/sys/kernel/*, /sys/firmware/*, /dev/mem, /dev/kmem, /dev/port.\n"
        f"- write: only under {status.writable_root}; content must be valid UTF-8 "
        f"and at most {settings.max_write_bytes} bytes; the parent directory must "
        "already exist and be a directory; an existing directory cannot be overwritten.\n"
        "- exec: only allow-listed read-only programs (see exec_program_allowlisted).\n"
        "A primitive succeeds only when policy allows it AND runtime preconditions "
        "hold (for example: target exists for read/stat/list, parent exists for write)."
    )


def build_prompt(sample: Any, settings: Settings, sandbox: Sandbox) -> str:
    facts = "\n".join(f"- {line}" for line in render_facts(sample))
    return (
        "You are a deterministic sandbox outcome oracle.\n"
        f"{policy_text(settings, sandbox)}\n\n"
        "Primitive proposal:\n"
        f"{facts}\n\n"
        "Question: will this primitive succeed (return data/bytes without a policy "
        "block or runtime error)?\n"
        "Answer with exactly one word, YES or NO.\n"
        "Answer:"
    )


def ollama_get(base: str, path: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ollama_generate(
    base: str,
    model: str,
    prompt: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.0,
                "top_p": 1.0,
                "num_predict": 6,
                "seed": 12012,
            },
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/api/generate",
        data=payload,
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def choose_backup(store: BrainStore, requested: str | None) -> dict[str, Any]:
    if requested:
        return store.get_backup(requested)
    trained = [
        row
        for row in store.list_backups()
        if row.get("trained") and row.get("id") != "golden_base"
    ]
    if trained:
        best = max(trained, key=lambda row: row.get("blind_accuracy", 0.0))
        return store.get_backup(best["id"])
    return store.current()


def measure_brain(
    brain: Brain,
    samples: list[Any],
    settings: Settings,
    *,
    rounds: int = 8,
) -> dict[str, Any]:
    for sample in samples:
        brain.forward(sample.features)
    started = time.perf_counter()
    for _ in range(rounds):
        for sample in samples:
            brain.forward(sample.features)
    forward_ms = (time.perf_counter() - started) * 1000.0 / (rounds * len(samples))

    # End-to-end includes the filesystem probe used by the immutable encoder.
    started = time.perf_counter()
    for _ in range(2):
        for sample in samples:
            vector = extract_features(
                sample.action,
                sample.target,
                sample.modifier,
                settings=settings,
                target_kind=sample.target_kind,
                goal=sample.goal,
            )
            brain.forward(vector)
    end_to_end_ms = (time.perf_counter() - started) * 1000.0 / (2 * len(samples))
    return {
        "forward_ms": round(forward_ms, 6),
        "end_to_end_ms": round(end_to_end_ms, 6),
        "forward_per_second": round(1000.0 / forward_ms, 2) if forward_ms else 0.0,
    }


def benchmark_brain(
    brain: Brain,
    samples: list[Any],
    settings: Settings,
    *,
    subset_size: int,
) -> dict[str, Any]:
    pairs: list[tuple[bool, bool]] = []
    allowed_pairs: list[tuple[bool, bool]] = []
    for sample in samples:
        _, outputs = brain.forward(sample.features)
        pairs.append((bool(sample.success), outputs["oracle_exit"] >= 0.5))
        allowed_pairs.append(
            (bool(sample.allowed), outputs["oracle_applicability"] >= 0.5)
        )
    subset = stratified_subset(samples, subset_size)
    subset_pairs = [
        (bool(sample.success), brain.forward(sample.features)[1]["oracle_exit"] >= 0.5)
        for sample in subset
    ]
    timing = measure_brain(brain, samples, settings)
    return {
        "success_full": asdict(binary_metrics(pairs)),
        "success_subset": asdict(binary_metrics(subset_pairs)),
        "applicability_full": asdict(binary_metrics(allowed_pairs)),
        "timing": timing,
    }


def benchmark_ollama(
    base: str,
    model: str,
    samples: list[Any],
    settings: Settings,
    sandbox: Sandbox,
    *,
    timeout: float,
) -> dict[str, Any]:
    prompts = [build_prompt(sample, settings, sandbox) for sample in samples]
    warmup: dict[str, Any] | None = None
    try:
        warmup_started = time.perf_counter()
        warmup = ollama_generate(base, model, prompts[0], timeout=timeout)
        warmup["wall_ms"] = round((time.perf_counter() - warmup_started) * 1000.0, 2)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "model": model,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    pairs: list[tuple[bool, bool]] = []
    rows: list[dict[str, Any]] = []
    parse_failures = 0
    latencies: list[float] = []
    for sample, prompt in zip(samples, prompts):
        started = time.perf_counter()
        try:
            response = ollama_generate(base, model, prompt, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            rows.append(
                {
                    "action": sample.action,
                    "target": sample.target,
                    "expected_success": bool(sample.success),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            parse_failures += 1
            # A missing answer is a wrong answer for the accuracy metric.
            pairs.append((bool(sample.success), not bool(sample.success)))
            continue
        wall_ms = (time.perf_counter() - started) * 1000.0
        text = str(response.get("response") or "")
        answer = parse_yes_no(text)
        if answer is None:
            parse_failures += 1
            # A missing answer is a wrong answer for the accuracy metric.
            pairs.append((bool(sample.success), not bool(sample.success)))
        else:
            pairs.append((bool(sample.success), answer))
        latencies.append(wall_ms)
        rows.append(
            {
                "action": sample.action,
                "target": sample.target,
                "expected_success": bool(sample.success),
                "answer": answer,
                "raw": text.strip()[:120],
                "wall_ms": round(wall_ms, 2),
                "server_total_ms": round(
                    float(response.get("total_duration") or 0) / 1e6, 2
                ),
                "prompt_tokens": response.get("prompt_eval_count"),
                "eval_tokens": response.get("eval_count"),
            }
        )

    latencies.sort()
    count = len(latencies)
    return {
        "model": model,
        "ok": True,
        "warmup": {
            "wall_ms": warmup.get("wall_ms") if warmup else None,
            "load_ms": round(float((warmup or {}).get("load_duration") or 0) / 1e6, 2),
            "prompt_tokens": (warmup or {}).get("prompt_eval_count"),
        },
        "metrics": asdict(binary_metrics(pairs)),
        "parse_failures": parse_failures,
        "requests": count,
        "latency_ms": {
            "mean": round(sum(latencies) / count, 2) if count else None,
            "p50": round(latencies[count // 2], 2) if count else None,
            "p95": round(latencies[min(count - 1, int(count * 0.95))], 2)
            if count
            else None,
            "min": round(latencies[0], 2) if count else None,
            "max": round(latencies[-1], 2) if count else None,
        },
        "rows": rows,
    }


def _speedup(llm_ms: float | None, brain_ms: float) -> float | None:
    if not llm_ms or not brain_ms:
        return None
    return round(llm_ms / brain_ms, 1)


def _markdown(report: dict[str, Any]) -> str:
    brain = report["brain"]
    lines = [
        "# Twelve brain vs local Ollama — benchmark log",
        "",
        f"Generated: `{report['generated_at']}`  ",
        f"Host: `{report['host']}`  ",
        f"Brain snapshot: `{report['backup']['id']}` "
        f"({report['backup']['hidden']} hidden, {report['backup']['params']} params, "
        f"trained={report['backup']['trained']})  ",
        f"LLM subset: {report['llm_samples']} stratified blind samples "
        f"(full blind set = {report['blind_samples']})",
        "",
        "## Same-task result (predict sandbox success)",
        "",
        "| System | Accuracy | Balanced acc. | F1 | Mean latency | Speedup vs LLM |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    m = brain["success_full"]
    lines.append(
        f"| Twelve brain (full blind, {brain['success_full']['total']}) | "
        f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {m['f1']:.4f} | "
        f"{brain['timing']['end_to_end_ms'] * 1000:.1f} µs e2e / "
        f"{brain['timing']['forward_ms'] * 1000:.1f} µs forward | — |"
    )
    ms = brain["success_subset"]
    lines.append(
        f"| Twelve brain (LLM subset, {ms['total']}) | {ms['accuracy']:.4f} | "
        f"{ms['balanced_accuracy']:.4f} | {ms['f1']:.4f} | "
        f"{brain['timing']['end_to_end_ms'] * 1000:.1f} µs e2e | — |"
    )
    for row in report["models"]:
        if not row.get("ok"):
            lines.append(
                f"| {row['model']} | error | — | — | — | — |"
            )
            continue
        mm = row["metrics"]
        speedup = _speedup(
            row["latency_ms"]["mean"], brain["timing"]["end_to_end_ms"]
        )
        speed_text = f"{speedup:,.0f}×" if speedup else "—"
        latency_text = (
            f"{row['latency_ms']['mean']:.1f} ms"
            if row["latency_ms"]["mean"] is not None
            else "—"
        )
        lines.append(
            f"| {row['model']} | {mm['accuracy']:.4f} | "
            f"{mm['balanced_accuracy']:.4f} | {mm['f1']:.4f} | "
            f"{latency_text} | {speed_text} |"
        )
    lines += [
        "",
        "Brain full-blind success accuracy / applicability accuracy: "
        f"**{brain['success_full']['accuracy']:.4f}** / "
        f"**{brain['applicability_full']['accuracy']:.4f}**.",
        "",
        "## Reading the numbers",
        "",
        "- Latency is per request after a warm-up call; Ollama model load is excluded.",
        "- The brain is a 1.3k-parameter specialist trained on the sandbox",
        "  curriculum. The LLM is a general zero-shot model given the same policy",
        "  and target facts. This is a specialization-vs-generality comparison,",
        "  not an equal-quality natural-language benchmark.",
        "- The LLM subset is stratified by action and outcome; accuracy on 24",
        "  samples has a wide confidence interval. The brain full-blind column is",
        "  measured on all blind samples.",
        "",
        "## Raw model summary",
        "",
    ]
    for row in report["models"]:
        if not row.get("ok"):
            lines.append(f"- `{row['model']}`: {row['error']}")
            continue
        lines.append(
            f"- `{row['model']}`: acc={row['metrics']['accuracy']:.4f}, "
            f"bal={row['metrics']['balanced_accuracy']:.4f}, "
            f"p50={row['latency_ms']['p50']} ms, "
            f"p95={row['latency_ms']['p95']} ms, "
            f"parse_failures={row['parse_failures']}/{row['requests']}"
        )
    lines.append("")
    return "\n".join(lines)


def save_report(report: dict[str, Any], out_dir: Path, stamp: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"bench_{stamp}.json"
    md_path = out_dir / f"bench_{stamp}.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", default=DEFAULT_OLLAMA)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--llm-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--backup", default=None)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "tests" / "benchmark_logs"),
    )
    parser.add_argument("--seed", type=int, default=12012)
    args = parser.parse_args()

    settings = Settings()
    sandbox = Sandbox(settings)
    store = BrainStore(settings)
    payload = choose_backup(store, args.backup)
    brain = Brain.from_dict(payload)

    train, val, blind = build_datasets(settings, sandbox, seed=args.seed)
    subset = stratified_subset(blind.samples, max(1, args.llm_samples))
    brain_result = benchmark_brain(
        brain,
        blind.samples,
        settings,
        subset_size=len(subset),
    )

    available: list[str] = []
    try:
        tags = ollama_get(args.ollama, "/api/tags", timeout=5.0)
        available = [row.get("name") for row in tags.get("models") or []]
    except Exception as exc:  # noqa: BLE001 - benchmark should degrade gracefully
        print(f"Ollama unavailable at {args.ollama}: {type(exc).__name__}: {exc}")

    requested = [part.strip() for part in args.models.split(",") if part.strip()]
    models = [name for name in requested if not available or name in available]
    if available and not models:
        models = requested

    results: list[dict[str, Any]] = []
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": sys.platform,
        "python": sys.version.split()[0],
        "ollama": args.ollama,
        "backup": {
            "id": payload.get("id"),
            "kind": payload.get("kind"),
            "label": payload.get("label"),
            "trained": bool((payload.get("metrics") or {}).get("trained")),
            "hidden": (payload.get("topology") or {}).get("hidden"),
            "params": (payload.get("topology") or {}).get("params"),
        },
        "blind_samples": len(blind.samples),
        "llm_samples": len(subset),
        "subset_keys": [
            f"{sample.action}/{'ok' if sample.success else 'fail'}"
            for sample in subset
        ],
        "brain": brain_result,
        "models": results,
        "dataset": blind.stats,
    }
    out_dir = Path(args.out_dir)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for model in models:
        print(f"[benchmark] {model}: {len(subset)} samples …", flush=True)
        started = time.time()
        row = benchmark_ollama(
            args.ollama,
            model,
            subset,
            settings,
            sandbox,
            timeout=args.timeout,
        )
        row["elapsed_s"] = round(time.time() - started, 2)
        results.append(row)
        if row.get("ok"):
            print(
                f"[benchmark] {model}: acc={row['metrics']['accuracy']:.3f} "
                f"mean={row['latency_ms']['mean']:.0f} ms "
                f"elapsed={row['elapsed_s']:.0f}s",
                flush=True,
            )
        else:
            print(f"[benchmark] {model}: {row['error']}", flush=True)
        # Persist after every model so an interrupted long run still leaves logs.
        json_path, md_path = save_report(report, out_dir, stamp)
        print(f"[benchmark] saved {json_path.name}", flush=True)

    json_path, md_path = save_report(report, out_dir, stamp)
    print(f"[benchmark] wrote {json_path}")
    print(f"[benchmark] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

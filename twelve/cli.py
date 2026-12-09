from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Sequence

from .ai.engine import ExpertSystem
from .builder import GraphBuilder
from .config import Settings, settings as default_settings
from .sandbox import Sandbox, SandboxError
from .server import serve
from .store import StateStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twelve",
        description="Twelve — Phase 1 OS graph skeleton",
    )
    parser.add_argument("--version", action="version", version="twelve 0.1.0")
    sub = parser.add_subparsers(dest="command")

    serve_parser = sub.add_parser("serve", help="start the web UI and API")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    scan_parser = sub.add_parser("scan", help="build and persist an OS graph")
    _add_scan_args(scan_parser)
    scan_parser.add_argument("--json", action="store_true", help="print machine-readable summary")

    snap_parser = sub.add_parser("snapshot", help="scan and create a named snapshot")
    _add_scan_args(snap_parser)

    action_parser = sub.add_parser("action", help="run a sandboxed primitive")
    action_parser.add_argument("action", choices=["read", "stat", "list", "exec"])
    action_parser.add_argument("target", help="path or allow-listed command")
    action_parser.add_argument("--modifier", default="{}", help="JSON object")

    sub.add_parser("sandbox-status", help="print sandbox capabilities")

    ai_status_parser = sub.add_parser("ai-status", help="print the static AI snapshot summary")
    ai_status_parser.add_argument("--json", action="store_true", help="print machine-readable summary")

    analyze_parser = sub.add_parser("analyze", help="run experts and oracle consilium")
    analyze_parser.add_argument("--focus", default=None, help="focus node id")
    analyze_parser.add_argument(
        "--goal",
        default="recon",
        choices=["recon", "privilege", "network", "defense"],
    )
    analyze_parser.add_argument("--max-hypotheses", type=int, default=12)
    analyze_parser.add_argument("--json", action="store_true", help="print full snapshot")

    return parser


def _add_scan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="filesystem root to scan (repeatable; must be under allowed roots)",
    )
    parser.add_argument("--no-proc", action="store_true", help="skip /proc sensor")
    parser.add_argument("--no-fs", action="store_true", help="skip filesystem sensor")
    parser.add_argument("--sys", action="store_true", help="include /sys/class (limited)")
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--max-entries", type=int, default=None)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    settings = default_settings
    try:
        if args.command == "serve":
            if args.host or args.port:
                settings = replace(
                    settings,
                    host=args.host or settings.host,
                    port=args.port or settings.port,
                )
            serve(settings)
            return 0

        if args.command in {"scan", "snapshot"}:
            graph = GraphBuilder(settings).build(
                fs_roots=args.root,
                include_proc=not args.no_proc,
                include_fs=not args.no_fs,
                include_sys=args.sys,
                max_depth=args.max_depth,
                max_entries=args.max_entries,
            )
            store = StateStore(settings)
            summary = store.set_graph(graph)
            if args.command == "snapshot":
                summary = store.snapshot()
            if getattr(args, "json", False):
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                stats = summary["stats"]
                print(f"snapshot: {summary['snapshot_id']}")
                print(f"nodes: {stats['nodes']}  edges: {stats['edges']}")
                print(f"node kinds: {stats['node_kinds']}")
                print(f"edge kinds: {stats['edge_kinds']}")
            return 0

        if args.command == "action":
            modifier = json.loads(args.modifier)
            if not isinstance(modifier, dict):
                raise ValueError("--modifier must be a JSON object")
            result = Sandbox(settings).run(args.action, args.target, modifier)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("returncode", 0) in (0, None) else 1

        if args.command == "sandbox-status":
            print(json.dumps(Sandbox(settings).status().to_dict(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "ai-status":
            store = StateStore(settings)
            system = ExpertSystem(settings, Sandbox(settings))
            summary = {
                **system.summary(),
                "graph": store.summary(),
            }
            if getattr(args, "json", False):
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                print(f"model: {summary['model_version']}")
                print(f"snapshot: {summary['snapshot_id']}")
                print(f"status: {summary['status']}  goal: {summary['goal']}")
                print(f"experts: {summary['experts']}  oracles: {summary['oracles']}")
                consilium = summary.get("consilium") or {}
                print(f"hypotheses: {consilium.get('hypotheses', 0)}  agreement: {consilium.get('agreement', 0)}")
            return 0

        if args.command == "analyze":
            store = StateStore(settings)
            graph = store.current_graph()
            if not graph.nodes:
                raise ValueError("graph is empty; run `twelve scan` first")
            system = ExpertSystem(settings, Sandbox(settings))
            snapshot = system.analyze(
                graph,
                focus_node_id=args.focus,
                goal=args.goal,
                max_hypotheses=args.max_hypotheses,
            )
            if getattr(args, "json", False):
                print(json.dumps(snapshot, ensure_ascii=False, indent=2))
            else:
                stats = snapshot["stats"]
                print(f"ai snapshot: {snapshot['snapshot_id']}")
                print(f"model: {snapshot['model_version']}  goal: {snapshot['goal']}")
                print(f"active experts: {stats['active_experts']}")
                print(
                    f"hypotheses: {stats['hypotheses']}  "
                    f"recommend: {stats['recommended']}  inspect: {stats['inspect']}  "
                    f"rejected: {stats['rejected']}"
                )
                print(f"agreement: {stats['agreement']}  uncertainty: {stats['uncertainty']}")
                for hypothesis in snapshot["hypotheses"][:8]:
                    print(
                        f"  [{hypothesis['verdict']:>9}] {hypothesis['score']:.4f} "
                        f"{hypothesis['action']['action']} {hypothesis['action']['target']} "
                        f"— {hypothesis['title']}"
                    )
            return 0
    except (SandboxError, PermissionError, FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

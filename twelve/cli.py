from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Sequence

from .actions import ActionExecutor
from .agent import AgentWorkflow
from .ai.engine import ExpertSystem
from .ai.neural import neural_status, train_applicability
from .architecture import MODULE_SPECS
from .bisect import BRAIN_METRICS, GRAPH_OPS, bisect_brain, bisect_graph
from .brain.service import BrainService
from .brain.store import QUARANTINE_CATEGORIES, BrainStore
from .builder import GraphBuilder
from .config import Settings, settings as default_settings
from .evolution import MODULE_CANDIDATES
from .language import ChatService
from .primitives import PRIMITIVE_CANDIDATES
from .sandbox import Sandbox, SandboxError
from .self_model import SelfModel
from .server import serve
from .store import StateStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twelve",
        description="Twelve — Phase 1 OS graph skeleton",
    )
    parser.add_argument("--version", action="version", version="twelve 0.2.0")
    sub = parser.add_subparsers(dest="command")

    serve_parser = sub.add_parser("serve", help="start the web UI and API")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    scan_parser = sub.add_parser("scan", help="build and persist an OS graph")
    _add_scan_args(scan_parser)
    scan_parser.add_argument("--json", action="store_true", help="print machine-readable summary")

    snap_parser = sub.add_parser("snapshot", help="scan and create a named snapshot")
    _add_scan_args(snap_parser)

    deltas_parser = sub.add_parser("deltas", help="inspect persisted graph transitions")
    deltas_parser.add_argument("--limit", type=int, default=20)
    deltas_parser.add_argument("--id", default=None, help="print one full delta")
    deltas_parser.add_argument("--json", action="store_true")

    versions_parser = sub.add_parser("versions", help="print the graph version chain")
    versions_parser.add_argument("--limit", type=int, default=20)
    versions_parser.add_argument("--json", action="store_true")

    bisect_parser = sub.add_parser(
        "bisect", help="binary-search graph versions or brain backups"
    )
    bisect_parser.add_argument("--mode", choices=["graph", "brain"], default="graph")
    bisect_parser.add_argument(
        "--node", default=None, help="find the first version with this node id"
    )
    bisect_parser.add_argument(
        "--absent",
        action="store_true",
        help="find the first version without --node",
    )
    bisect_parser.add_argument(
        "--edge", default=None, help="find the first version with this edge id"
    )
    bisect_parser.add_argument("--field", default=None, help="node/edge field to search")
    bisect_parser.add_argument(
        "--op", choices=sorted(GRAPH_OPS), default="eq", help="field comparison"
    )
    bisect_parser.add_argument("--value", default=None, help="field comparison value")
    bisect_parser.add_argument("--delta-score", type=float, default=None)
    bisect_parser.add_argument("--significant", action="store_true")
    bisect_parser.add_argument("--from-version", type=int, default=None)
    bisect_parser.add_argument("--to-version", type=int, default=None)
    bisect_parser.add_argument(
        "--metric", choices=sorted(BRAIN_METRICS), default="efficiency"
    )
    bisect_parser.add_argument("--below", type=float, default=None)
    bisect_parser.add_argument("--above", type=float, default=None)
    bisect_parser.add_argument("--since", default=None, help="backup id to start from")
    bisect_parser.add_argument("--json", action="store_true")

    action_parser = sub.add_parser("action", help="run a sandboxed primitive")
    action_parser.add_argument(
        "action",
        help="base primitive or a promoted evolved primitive (validated at runtime)",
    )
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

    brain_status_parser = sub.add_parser("brain-status", help="print neural brain status and backups")
    brain_status_parser.add_argument("--json", action="store_true", help="print machine-readable summary")

    brain_train_parser = sub.add_parser("brain-train", help="train the neural brain on the sandbox curriculum")
    brain_train_parser.add_argument("--epochs", type=int, default=30)
    brain_train_parser.add_argument("--lr", type=float, default=0.08)
    brain_train_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    brain_train_parser.add_argument("--limit", type=int, default=None)
    brain_train_parser.add_argument("--label", default="CLI training run")
    brain_train_parser.add_argument("--json", action="store_true")

    brain_evolve_parser = sub.add_parser("brain-evolve", help="run weight + structural evolution")
    brain_evolve_parser.add_argument("--generations", type=int, default=3)
    brain_evolve_parser.add_argument("--population", type=int, default=4)
    brain_evolve_parser.add_argument("--epochs-per-candidate", type=int, default=6)
    brain_evolve_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    brain_evolve_parser.add_argument("--limit", type=int, default=None)
    brain_evolve_parser.add_argument("--no-structural", action="store_true")
    brain_evolve_parser.add_argument(
        "--architecture",
        action="store_true",
        help="include architectural module candidates (LLM-audited)",
    )
    brain_evolve_parser.add_argument(
        "--llm-model", default=None, help="Ollama model used for the module audit"
    )
    brain_evolve_parser.add_argument("--json", action="store_true")

    agent_parser = sub.add_parser("agent-run", help="run the bounded agent workflow and write a report")
    agent_parser.add_argument(
        "--goal", default="recon", choices=["recon", "privilege", "network", "defense"]
    )
    agent_parser.add_argument("--max-steps", type=int, default=5)
    agent_parser.add_argument("--focus", default=None, help="focus node id")
    agent_parser.add_argument("--rescan", action="store_true", help="scan before running")
    agent_parser.add_argument("--json", action="store_true")

    brain_backup_parser = sub.add_parser("brain-backup", help="create an immutable manual backup")
    brain_backup_parser.add_argument("--label", default="Manual backup")
    brain_backup_parser.add_argument("--json", action="store_true")

    brain_restore_parser = sub.add_parser("brain-restore", help="restore the current pointer to a backup")
    brain_restore_parser.add_argument("backup_id")
    brain_restore_parser.add_argument("--json", action="store_true")

    brain_audit_parser = sub.add_parser("brain-audit", help="run the blind holdout protocol")
    brain_audit_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    brain_audit_parser.add_argument("--limit", type=int, default=None)
    brain_audit_parser.add_argument(
        "--quarantine-on-fail",
        action="store_true",
        help="archive the current line and roll back when the blind audit fails",
    )
    brain_audit_parser.add_argument(
        "--restore-to", default=None, help="stable backup used for rollback"
    )
    brain_audit_parser.add_argument("--json", action="store_true")

    quarantine_parser = sub.add_parser(
        "brain-quarantine", help="archive a bad line and optionally roll back"
    )
    quarantine_parser.add_argument(
        "--backup", default=None, help="backup id (default: current)"
    )
    quarantine_parser.add_argument("--reason", default="Manual quarantine")
    quarantine_parser.add_argument(
        "--category", choices=sorted(QUARANTINE_CATEGORIES), default="manual"
    )
    quarantine_parser.add_argument("--source", default="manual")
    quarantine_parser.add_argument(
        "--restore-to",
        default=None,
        help="stable backup id to restore after quarantining",
    )
    quarantine_parser.add_argument("--json", action="store_true")

    quarantine_list_parser = sub.add_parser(
        "brain-quarantine-list", help="list quarantined lines and negative examples"
    )
    quarantine_list_parser.add_argument("--limit", type=int, default=40)
    quarantine_list_parser.add_argument("--json", action="store_true")

    immune_parser = sub.add_parser(
        "brain-immune", help="blind audit, then quarantine and roll back on failure"
    )
    immune_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    immune_parser.add_argument("--limit", type=int, default=None)
    immune_parser.add_argument("--restore-to", default=None)
    immune_parser.add_argument("--dry-run", action="store_true")
    immune_parser.add_argument("--json", action="store_true")

    sub.add_parser(
        "brain-immune-status", help="show the three audit tiers and quarantine state"
    ).add_argument("--json", action="store_true")

    module_audit_parser = sub.add_parser(
        "brain-audit-module",
        help="run the semantic LLM usefulness audit for one module",
    )
    module_audit_parser.add_argument(
        "--module", required=True, choices=[spec.id for spec in MODULE_SPECS]
    )
    module_audit_parser.add_argument("--llm-model", default=None)
    module_audit_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    module_audit_parser.add_argument("--limit", type=int, default=None)
    module_audit_parser.add_argument("--json", action="store_true")

    sub.add_parser(
        "brain-evolution-status",
        help="show module/primitive foundry candidates and registry state",
    ).add_argument("--json", action="store_true")

    evolve_modules_parser = sub.add_parser(
        "brain-evolve-modules",
        help="validate and promote declarative modules through deterministic gates",
    )
    evolve_modules_parser.add_argument(
        "--candidate",
        action="append",
        choices=[candidate.id for candidate in MODULE_CANDIDATES],
        default=None,
    )
    evolve_modules_parser.add_argument(
        "--all", action="store_true", help="audit every reviewed candidate"
    )
    evolve_modules_parser.add_argument("--llm-model", default=None)
    evolve_modules_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    evolve_modules_parser.add_argument("--limit", type=int, default=None)
    evolve_modules_parser.add_argument("--json", action="store_true")

    evolve_primitives_parser = sub.add_parser(
        "brain-evolve-primitives",
        help="sandbox-probe and promote deterministic read-only primitives",
    )
    evolve_primitives_parser.add_argument(
        "--candidate",
        action="append",
        choices=[candidate.action for candidate in PRIMITIVE_CANDIDATES],
        default=None,
    )
    evolve_primitives_parser.add_argument(
        "--all", action="store_true", help="audit every reviewed candidate"
    )
    evolve_primitives_parser.add_argument("--json", action="store_true")

    chat_parser = sub.add_parser(
        "chat",
        help="talk to Twelve; human text and teacher answers train the dialogue model",
    )
    chat_parser.add_argument("message", nargs="?", default=None, help="single message")
    chat_parser.add_argument("--no-learn", action="store_true", help="do not train this turn")
    chat_parser.add_argument("--no-teacher", action="store_true", help="never ask the LLM")
    chat_parser.add_argument("--seed", type=int, default=None)
    chat_parser.add_argument("--json", action="store_true")

    accept_parser = sub.add_parser(
        "chat-accept",
        help="accept the last bot reply and train on it as human-vetted text",
    )
    accept_parser.add_argument("--json", action="store_true")

    sub.add_parser("self-status", help="show the shared self-model").add_argument(
        "--json", action="store_true"
    )
    sub.add_parser(
        "reflect", help="deterministically summarize real experience into the self-model"
    ).add_argument("--json", action="store_true")
    sub.add_parser("language-status", help="show the character dialogue model").add_argument(
        "--json", action="store_true"
    )

    language_train_parser = sub.add_parser(
        "language-train",
        help="retrain the character dialogue model on the seed corpus and vetted turns",
    )
    language_train_parser.add_argument("--epochs", type=int, default=10)
    language_train_parser.add_argument("--json", action="store_true")

    workspace_list_parser = sub.add_parser(
        "workspace-list", help="list files in the isolated writable workspace"
    )
    workspace_list_parser.add_argument("--json", action="store_true")

    workspace_write_parser = sub.add_parser(
        "workspace-write", help="write a file inside the isolated writable workspace"
    )
    workspace_write_parser.add_argument("path")
    workspace_write_parser.add_argument("--content", default="")
    workspace_write_parser.add_argument("--append", action="store_true")
    workspace_write_parser.add_argument("--json", action="store_true")

    sub.add_parser(
        "neural-status", help="show the neural applicability scorer"
    ).add_argument("--json", action="store_true")

    neural_train_parser = sub.add_parser(
        "neural-train",
        help="train a small neural applicability scorer on real sandbox outcomes",
    )
    neural_train_parser.add_argument("--seed", type=int, default=default_settings.brain_seed)
    neural_train_parser.add_argument("--limit", type=int, default=None)
    neural_train_parser.add_argument("--epochs", type=int, default=40)
    neural_train_parser.add_argument("--json", action="store_true")

    return parser


def _brain(settings: Settings) -> BrainService:
    return BrainService(settings, Sandbox(settings))


def _bisect_target(args: argparse.Namespace) -> dict[str, object]:
    if args.node:
        if args.absent:
            return {"kind": "absent_node", "id": args.node}
        return {"kind": "node", "id": args.node}
    if args.edge:
        return {"kind": "edge", "id": args.edge}
    if args.field:
        if args.value is None and args.op != "exists":
            raise ValueError(f"--field with --op {args.op} needs --value")
        return {
            "kind": "field",
            "field": args.field,
            "op": args.op,
            "value": args.value,
        }
    if args.delta_score is not None:
        return {"kind": "delta_score", "value": args.delta_score}
    if args.significant:
        return {"kind": "significant"}
    raise ValueError(
        "graph bisection needs --node, --edge, --field, --delta-score or --significant"
    )


def _print_bisect(result: dict[str, object]) -> None:
    if result.get("mode") == "brain":
        print(
            f"brain bisect: {result['metric']} {result['direction']} "
            f"{result['threshold']}  method={result['method']}  checked={len(result['checks'])}"
        )
    else:
        target = result["target"]
        print(
            f"graph bisect: {target}  method={result['method']}  "
            f"checked={len(result['checks'])}"
        )
    first = result.get("first_true")
    last = result.get("last_false")
    if first:
        label = first.get("version", first.get("id"))
        print(f"first match: {label}")
    else:
        print("first match: none")
    if last:
        label = last.get("version", last.get("id"))
        print(f"last non-match: {label}")
    print(f"monotonic: {result.get('monotonic')}")
    brain = result.get("mode") == "brain"
    for row in result.get("checks") or []:
        hit = row.get("bad") if brain else row.get("match")
        marker = "match" if hit else "no"
        label = row.get("id") if brain else row.get("version")
        print(f"  {label}  {marker}")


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
                print(f"snapshot: {summary['snapshot_id']}  version: {summary.get('version', 0)}")
                print(f"nodes: {stats['nodes']}  edges: {stats['edges']}")
                print(f"node kinds: {stats['node_kinds']}")
                print(f"edge kinds: {stats['edge_kinds']}")
                last = summary.get("last_delta") or {}
                if last:
                    print(
                        f"delta v{last.get('version', 0)}: "
                        f"{last.get('id')}  {last.get('summary')}"
                    )
            return 0

        if args.command == "versions":
            store = StateStore(settings)
            rows = store.list_versions(args.limit)
            if getattr(args, "json", False):
                print(
                    json.dumps(
                        {"ok": True, "version": store.summary().get("version", 0), "versions": rows},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                for row in rows:
                    marker = "initial" if row.get("initial") else (
                        "significant" if row.get("significant") else "idle"
                    )
                    print(
                        f"v{row.get('version', 0):>3}  {row['id']}  "
                        f"score={row['score']}  {marker}  {row['summary']}"
                    )
            return 0

        if args.command == "bisect":
            if args.mode == "brain":
                if (args.below is None) == (args.above is None):
                    raise ValueError("brain bisection needs exactly one of --below/--above")
                result = bisect_brain(
                    BrainStore(settings),
                    metric=args.metric,
                    direction="below" if args.below is not None else "above",
                    threshold=args.below if args.below is not None else args.above,
                    since=args.since,
                )
            else:
                target = _bisect_target(args)
                result = bisect_graph(
                    StateStore(settings),
                    target,
                    from_version=args.from_version,
                    to_version=args.to_version,
                )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                _print_bisect(result)
            return 0 if result.get("ok") else 1

        if args.command == "deltas":
            store = StateStore(settings)
            if args.id:
                payload = {"ok": True, "delta": store.load_delta(args.id)}
            else:
                payload = {
                    "ok": True,
                    "deltas": store.list_deltas(args.limit),
                    "last": store.summary().get("last_delta"),
                }
            if getattr(args, "json", False):
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            elif args.id:
                delta = payload["delta"]
                print(f"delta: {delta['id']}  {delta.get('summary')}")
                print(
                    f"nodes {delta['counts']['nodes_before']} → "
                    f"{delta['counts']['nodes_after']}  "
                    f"edges {delta['counts']['edges_before']} → "
                    f"{delta['counts']['edges_after']}"
                )
                for row in delta.get("highlights") or []:
                    print(f"  {row['change']:>7} {row['kind']} {row['label']}")
            else:
                for row in payload["deltas"]:
                    print(
                        f"{row['id']}  score={row['score']}  "
                        f"{'significant' if row['significant'] else 'idle'}  "
                        f"{row['summary']}"
                    )
                last = payload.get("last") or {}
                if last:
                    print(f"latest: {last.get('id')}  {last.get('summary')}")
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

        if args.command == "agent-run":
            sandbox = Sandbox(settings)
            actions = ActionExecutor(settings, sandbox)
            ai = ExpertSystem(settings, sandbox)
            store = StateStore(settings)
            builder = GraphBuilder(settings)
            workflow = AgentWorkflow(settings, sandbox, actions, ai, store, builder)
            result = workflow.run(
                goal=args.goal,
                max_steps=args.max_steps,
                focus_node_id=args.focus,
                rescan=args.rescan,
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"agent: {result['goal']} · executed {result['executed']} · "
                      f"succeeded {result['succeeded']}")
                for step in result["steps"]:
                    status = "ok" if step.get("ok") else ("blocked" if not step.get("allowed") else "failed")
                    print(f"  {step['action']} {step['target']} -> {status}")
                print(f"report: {result.get('report_path')}")
            return 0

        if args.command == "brain-status":
            brain = _brain(settings)
            payload = {
                "status": brain.status(),
                "backups": brain.store.list_backups(),
                "quarantine": brain.store.list_quarantine(40),
                "events": brain.store.events(40),
            }
            if getattr(args, "json", False):
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                status = payload["status"]
                print(f"current: {status['current_id']}  kind: {status['kind']}")
                print(f"golden: {status['golden_id']}  efficiency: {status['golden']['efficiency']}")
                print(
                    f"efficiency: {status['efficiency']}  accuracy: {status['accuracy']}  "
                    f"blind: {status['blind_accuracy']}  trained: {status['trained']}"
                )
                topology = status.get("topology") or {}
                print(
                    f"hidden: {topology.get('hidden', 0)}  params: {topology.get('params', 0)}  "
                    f"sparsity: {topology.get('sparsity', 0)}"
                )
                print(f"backups: {len(payload['backups'])}")
                print(f"quarantine: {len(payload['quarantine'])}")
                for row in payload["backups"][:10]:
                    print(
                        f"  {'*' if row['current'] else ' '} {row['id']} "
                        f"[{row['kind']}] eff={row['efficiency']} blind={row['blind_accuracy']} "
                        f"{row['label']}"
                    )
            return 0

        if args.command == "brain-train":
            result = _brain(settings).train(
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
                limit=args.limit,
                label=args.label,
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                before = result["before"]
                after = result["after"]
                print(f"backup: {result['backup']['id']}")
                print(
                    f"efficiency: {before['efficiency']} → {after['efficiency']}  "
                    f"accuracy: {before['accuracy']} → {after['accuracy']}  "
                    f"blind: {before['blind_accuracy']} → {after['blind_accuracy']}"
                )
                print(f"elapsed: {result['elapsed_s']}s  dataset: {result['dataset']['samples']} samples")
            return 0

        if args.command == "brain-evolve":
            result = _brain(settings).evolve(
                generations=args.generations,
                population=args.population,
                structural=not args.no_structural,
                architecture=getattr(args, "architecture", False),
                epochs_per_candidate=args.epochs_per_candidate,
                seed=args.seed,
                limit=args.limit,
                llm_model=getattr(args, "llm_model", None),
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"accepted: {result['accepted']}  rejected: {result['rejected']}")
                for row in result["chain"]:
                    print(
                        f"  g{row['generation']}: {row['decision']} {row['winner']} "
                        f"({row['current_efficiency']} → {row['candidate_efficiency']}, "
                        f"params {row['current_params']} → {row['candidate_params']})"
                    )
                print(f"final: {result['final_id']}")
            return 0

        if args.command == "brain-backup":
            result = _brain(settings).create_backup(args.label)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "brain-restore":
            result = _brain(settings).restore(args.backup_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "brain-evolution-status":
            result = _brain(settings).evolution_status()
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                modules = result["modules"]
                primitives = result["primitives"]
                print(
                    f"architecture: {result['architecture']['version']}  "
                    f"heads={len(result['architecture']['heads'])}  "
                    f"pending={len(result['architecture']['pending'])}"
                )
                print(
                    f"evolved modules: {len(modules['registered'])} registered  "
                    f"{len(modules['persisted'])} persisted  "
                    f"{len(modules['candidates'])} candidates"
                )
                for row in modules["candidates"]:
                    print(
                        f"  module {row['id']}  valid={row['valid']}  "
                        f"registered={row['registered']}"
                    )
                print(
                    f"evolved primitives: {len(primitives['registered'])} registered  "
                    f"{len(primitives['persisted'])} persisted  "
                    f"{len(primitives['candidates'])} candidates"
                )
                for row in primitives["candidates"]:
                    print(
                        f"  primitive {row['action']}  valid={row['valid']}  "
                        f"registered={row['registered']}"
                    )
            return 0

        if args.command == "brain-evolve-modules":
            result = _brain(settings).evolve_modules(
                candidates=getattr(args, "candidate", None),
                promote_all=getattr(args, "all", False),
                model=getattr(args, "llm_model", None),
                seed=args.seed,
                limit=args.limit,
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"promoted: {', '.join(result['promoted']) or 'none'}")
                for row in result["results"]:
                    audit = row.get("audit") or {}
                    print(
                        f"  {row['candidate']}: "
                        f"{'promoted' if row['promoted'] else 'rejected'}  "
                        f"valid={row['validation']['ok']}  "
                        f"audit_useful={audit.get('useful')}"
                    )
                    if row.get("reason"):
                        print(f"    reason: {row['reason']}")
            return 0

        if args.command == "brain-evolve-primitives":
            result = _brain(settings).evolve_primitives(
                candidates=getattr(args, "candidate", None),
                promote_all=getattr(args, "all", False),
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"promoted: {', '.join(result['promoted']) or 'none'}")
                for row in result["results"]:
                    print(
                        f"  {row['candidate']}: "
                        f"{'promoted' if row['promoted'] else 'rejected'}  "
                        f"valid={row['validation']['ok']}"
                    )
                    if row.get("reason"):
                        print(f"    reason: {row['reason']}")
                print(f"feature dimension: {result['feature_dim']}")
            return 0

        if args.command in {
            "chat",
            "chat-accept",
            "self-status",
            "reflect",
            "language-status",
            "language-train",
            "workspace-list",
            "workspace-write",
        }:
            sandbox = Sandbox(settings)
            self_model = SelfModel(settings)
            service = ChatService(settings, self_model=self_model, lazy=True)

            if args.command == "chat":
                teach = False if getattr(args, "no_teacher", False) else None
                learn = not getattr(args, "no_learn", False)
                if args.message:
                    result = service.chat(
                        args.message, learn=learn, teach=teach, seed=args.seed
                    )
                    if getattr(args, "json", False):
                        print(json.dumps(result, ensure_ascii=False, indent=2))
                    else:
                        print(result["reply"])
                        if result.get("teacher_used"):
                            print("[teacher]", file=sys.stderr)
                else:
                    print("Twelve: говори. :accept — принять прошлый ответ, Ctrl-D — выход.")
                    for line in sys.stdin:
                        text = line.strip()
                        if not text:
                            continue
                        if text == ":accept":
                            accepted = service.accept_last()
                            print(
                                "Twelve: принял." if accepted.get("ok") else "Twelve: нечего принимать."
                            )
                            continue
                        result = service.chat(text, learn=learn, teach=teach)
                        print(f"Twelve: {result['reply']}")
                return 0

            if args.command == "chat-accept":
                result = service.accept_last()
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    print("accepted" if result.get("ok") else result.get("reason", "nothing"))
                return 0

            if args.command == "self-status":
                result = self_model.status()
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    print(result["identity"])
                    print(f"turns: {result['turns']}  reflections: {result['reflections']}")
                    print("goals: " + "; ".join(result["goals"]))
                    print("boundaries: " + "; ".join(result["boundaries"]))
                    if result["last_reflection"]:
                        print("last: " + result["last_reflection"])
                return 0

            if args.command == "reflect":
                brain = BrainService(settings, sandbox)
                result = self_model.reflect(
                    {
                        "brain": brain.status(),
                        "graph": StateStore(settings).summary().get("stats") or {},
                        "actions": ActionExecutor(settings, sandbox).recent(12),
                        "language": service.model.status(),
                        "workspace": sandbox.workspace_files(32),
                        "quarantine": brain.store.list_quarantine(40),
                    }
                )
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    print(result["narrative"])
                return 0

            if args.command == "language-status":
                result = service.snapshot()
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    language = result["language"]
                    if not language:
                        print(f"trained=False turns={result['turns']}")
                    else:
                        print(
                            f"chars={language['chars']} params={language['params']} "
                            f"trained_chars={language['trained_chars']} turns={result['turns']}"
                        )
                    print(f"teacher: {result['teacher']}")
                return 0

            if args.command == "language-train":
                result = service.train_seed(epochs=args.epochs)
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    language = result["language"]
                    print(
                        f"pairs={result['pairs']} loss={result['loss']} "
                        f"chars={language['chars']} trained_chars={language['trained_chars']}"
                    )
                return 0

            if args.command == "workspace-list":
                result = {
                    "ok": True,
                    "workspace_root": str(sandbox.workspace_root),
                    "files": sandbox.workspace_files(64),
                }
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    print(result["workspace_root"])
                    for row in result["files"]:
                        print(f"  {row['path']}  {row['size']}b")
                return 0

            if args.command == "workspace-write":
                result = sandbox.workspace_write(
                    args.path, args.content, append=args.append
                )
                if getattr(args, "json", False):
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    print(f"wrote {result['path']} ({result['bytes']} bytes)")
                return 0

        if args.command == "neural-status":
            result = neural_status(settings)
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"enabled: {result.get('enabled')}  trained: {result.get('trained')}")
                metrics = result.get("metrics") or {}
                blind = metrics.get("blind") or {}
                if blind:
                    print(
                        f"blind accuracy: {blind.get('accuracy')}  "
                        f"samples: {blind.get('samples')}"
                    )
                print(f"path: {result.get('path')}")
            return 0

        if args.command == "neural-train":
            result = train_applicability(
                settings,
                Sandbox(settings),
                seed=args.seed,
                limit=args.limit,
                epochs=args.epochs,
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                blind = (result.get("metrics") or {}).get("blind") or {}
                print(
                    f"enabled: {result['enabled']}  params: {result['params']}  "
                    f"blind accuracy: {blind.get('accuracy')}  "
                    f"samples: {blind.get('samples')}"
                )
                print(f"path: {result['path']}")
            return 0

        if args.command == "brain-audit":
            result = _brain(settings).audit(
                seed=args.seed,
                limit=args.limit,
                quarantine_on_fail=getattr(args, "quarantine_on_fail", False),
                restore_to=getattr(args, "restore_to", None),
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"verdict: {result['verdict']}")
                for name, passed in result["criteria"].items():
                    print(f"  {'ok ' if passed else 'FAIL'} {name}")
                print(
                    f"current efficiency: {result['current']['efficiency']}  "
                    f"golden: {result['golden']['efficiency']}"
                )
                print(f"blind samples: {result['blind_samples']}")
                quarantine = result.get("quarantine")
                if quarantine:
                    print(
                        f"quarantine: {quarantine.get('id')} "
                        f"{quarantine.get('category')} → {quarantine.get('restored_to')}"
                    )
            return 0

        if args.command == "brain-quarantine":
            result = _brain(settings).quarantine(
                getattr(args, "backup", None),
                reason=args.reason,
                category=args.category,
                source=args.source,
                restore_to=getattr(args, "restore_to", None),
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                row = result["quarantine"]
                print(f"quarantine: {row['id']}  {row['category']}  {row['backup_id']}")
                print(f"reason: {row['reason']}")
                print(f"status: {row['status']}")
                if row.get("restored_to"):
                    print(f"rolled back to: {row['restored_to']}")
                print(f"current: {result['current_id']}")
            return 0

        if args.command == "brain-quarantine-list":
            result = _brain(settings).list_quarantine(args.limit)
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                rows = result["quarantine"]
                print(f"quarantine: {len(rows)}")
                for row in rows:
                    print(
                        f"  {row['id']}  {row['category']}  {row['backup_id']}  "
                        f"{row['status']}  {row['reason']}"
                    )
                print(f"negative examples: {len(result['negative_examples'])}")
            return 0

        if args.command == "brain-immune-status":
            result = _brain(settings).immune_status()
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                for name, tier in result["tiers"].items():
                    print(
                        f"{name:>6}: {tier.get('status')}  "
                        f"advisory={tier.get('advisory')}"
                    )
                state = result["quarantine"]
                print(
                    f"quarantine: {state['count']} total / {state['active']} active  "
                    f"stable={result['stable_point']}"
                )
            return 0

        if args.command == "brain-immune":
            result = _brain(settings).immune(
                seed=args.seed,
                limit=args.limit,
                restore_to=getattr(args, "restore_to", None),
                dry_run=getattr(args, "dry_run", False),
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"verdict: {result['verdict']}  action: {result['action']}")
                if result.get("reason"):
                    print(f"reason: {result['reason']}")
                if result.get("category"):
                    print(f"category: {result['category']}")
                if result.get("restore_to"):
                    print(f"restore to: {result['restore_to']}")
                if result.get("quarantine"):
                    print(f"quarantine: {result['quarantine']['id']}")
                print(f"current: {result['current_id']}")
            return 0

        if args.command == "brain-audit-module":
            result = _brain(settings).audit_module(
                args.module,
                model=getattr(args, "llm_model", None),
                seed=args.seed,
                limit=args.limit,
            )
            if getattr(args, "json", False):
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                audit = result["audit"]
                print(
                    f"module: {result['module']['id']}  "
                    f"pending={result['pending']}  "
                    f"useful={audit.get('useful')}  "
                    f"score={audit.get('score')}  "
                    f"confidence={audit.get('confidence')}"
                )
                if audit.get("understanding"):
                    print(f"understanding: {audit['understanding']}")
                if audit.get("distinct_from"):
                    print(f"distinct from: {', '.join(audit['distinct_from'])}")
                if audit.get("positive_example"):
                    print(f"positive: {audit['positive_example']}")
                if audit.get("negative_example"):
                    print(f"negative: {audit['negative_example']}")
                if audit.get("rejected_by"):
                    print(f"rejected by: {', '.join(audit['rejected_by'])}")
                print(f"reason: {audit.get('reason', '')}")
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

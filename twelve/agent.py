from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .actions import ActionExecutor
from .ai.engine import ExpertSystem
from .builder import GraphBuilder
from .config import Settings
from .sandbox import Sandbox
from .store import StateStore


class AgentWorkflow:
    """First agent-level workflow: graph -> analysis -> safe primitives -> report.

    The agent is deliberately bounded and policy-gated. It can only execute
    primitives that already passed the sandbox policy, it has a step budget,
    and every step is written to the normal action log. It never invents new
    primitives or tools.
    """

    def __init__(
        self,
        settings: Settings,
        sandbox: Sandbox,
        actions: ActionExecutor,
        ai: ExpertSystem,
        store: StateStore,
        builder: GraphBuilder,
    ) -> None:
        self.settings = settings
        self.sandbox = sandbox
        self.actions = actions
        self.ai = ai
        self.store = store
        self.builder = builder

    def run(
        self,
        *,
        goal: str = "recon",
        max_steps: int = 5,
        focus_node_id: str | None = None,
        rescan: bool = False,
    ) -> dict[str, Any]:
        goal = (goal or "recon").strip().lower()
        if goal not in {"recon", "privilege", "network", "defense"}:
            raise ValueError(f"unknown goal: {goal}")
        max_steps = max(1, min(12, int(max_steps)))
        started = time.time()

        graph = self.store.current_graph()
        if rescan or not graph.nodes:
            graph = self.builder.build()
            self.store.set_graph(graph)
            self.actions.reset_budget()

        analysis = self.ai.analyze(
            graph,
            focus_node_id=focus_node_id or None,
            goal=goal,
            max_hypotheses=max(6, max_steps * 3),
        )
        hypotheses = analysis.get("hypotheses") or []
        steps: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for hypothesis in hypotheses:
            if len(steps) >= max_steps:
                break
            verdict = hypothesis.get("verdict")
            if verdict not in {"recommend", "inspect"}:
                continue
            action_spec = hypothesis.get("action") or {}
            action = str(action_spec.get("action") or "")
            target = str(action_spec.get("target") or "")
            modifier = action_spec.get("modifier") or {}
            if not action or not target:
                continue
            key = (action, target)
            if key in seen:
                continue
            seen.add(key)
            allowed, reason = self.sandbox.policy_check(action, target, modifier)
            if not allowed:
                steps.append(
                    {
                        "hypothesis_id": hypothesis.get("id"),
                        "title": hypothesis.get("title"),
                        "expert_id": hypothesis.get("expert_id"),
                        "action": action,
                        "target": target,
                        "allowed": False,
                        "ok": False,
                        "error": reason,
                        "summary": {},
                    }
                )
                continue
            result = self.actions.execute(action, target, modifier)
            steps.append(
                {
                    "hypothesis_id": hypothesis.get("id"),
                    "title": hypothesis.get("title"),
                    "expert_id": hypothesis.get("expert_id"),
                    "verdict": verdict,
                    "score": hypothesis.get("score"),
                    "action": action,
                    "target": target,
                    "allowed": True,
                    "ok": bool(result.get("ok")),
                    "error": result.get("error"),
                    "elapsed_ms": result.get("elapsed_ms"),
                    "summary": _summary(result),
                }
            )

        report = self._report(goal, steps, analysis, started)
        report_path = self._write_report(report)
        return {
            "ok": True,
            "goal": goal,
            "focus_node_id": focus_node_id,
            "graph_snapshot_id": analysis.get("graph_snapshot_id"),
            "analysis": {
                "snapshot_id": analysis.get("snapshot_id"),
                "stats": analysis.get("stats") or {},
                "consilium": analysis.get("consilium") or {},
            },
            "steps": steps,
            "executed": sum(1 for step in steps if step["allowed"]),
            "succeeded": sum(1 for step in steps if step.get("ok")),
            "report_path": str(report_path) if report_path else None,
            "report": report,
            "elapsed_s": round(time.time() - started, 3),
        }

    def _report(
        self,
        goal: str,
        steps: list[dict[str, Any]],
        analysis: dict[str, Any],
        started: float,
    ) -> str:
        consilium = analysis.get("consilium") or {}
        stats = analysis.get("stats") or {}
        lines = [
            f"# Twelve agent report · {goal}",
            "",
            f"- graph: `{analysis.get('graph_snapshot_id')}`",
            f"- hypotheses: {stats.get('hypotheses', 0)} "
            f"(recommend {stats.get('recommended', 0)}, inspect {stats.get('inspect', 0)})",
            f"- consilium agreement: {consilium.get('agreement', 0)}",
            f"- executed: {sum(1 for step in steps if step['allowed'])} / selected {len(steps)}",
            f"- succeeded: {sum(1 for step in steps if step.get('ok'))}",
            "",
            "## Steps",
            "",
        ]
        if not steps:
            lines.append("No safe hypotheses were selected.")
        for index, step in enumerate(steps, start=1):
            status = "ok" if step.get("ok") else ("blocked" if not step.get("allowed") else "failed")
            lines.append(
                f"{index}. **{step.get('action')}** `{step.get('target')}` — {status}"
            )
            if step.get("title"):
                lines.append(f"   - hypothesis: {step['title']} ({step.get('verdict', 'n/a')})")
            if step.get("error"):
                lines.append(f"   - error: `{step['error']}`")
            summary = step.get("summary") or {}
            if summary:
                compact = ", ".join(f"{key}={value}" for key, value in summary.items())
                lines.append(f"   - result: {compact}")
        lines.extend(
            [
                "",
                "## Boundary",
                "",
                "All steps ran through the normal policy sandbox and action budget. "
                "This report is written inside the isolated writable workspace; "
                "the rest of the host remains read-only.",
                "",
            ]
        )
        return "\n".join(lines)

    def _write_report(self, report: str) -> Path | None:
        try:
            reports = Path(self.settings.workspace_dir) / "reports"
            reports.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            path = reports / f"agent-{stamp}-{int(time.time() % 1000):03d}.md"
            self.sandbox.write_text(path, {"content": report[: self.settings.max_write_bytes]})
            return path
        except Exception:
            return None


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("ok"):
        return {"error": result.get("error")}
    action = result.get("action")
    if action == "read":
        return {"bytes": result.get("bytes"), "truncated": result.get("truncated")}
    if action == "list":
        return {"count": result.get("count")}
    if action == "stat":
        return {"type": result.get("type"), "size": result.get("size")}
    if action == "write":
        return {"bytes": result.get("bytes"), "created": result.get("created")}
    if action == "exec":
        return {"returncode": result.get("returncode")}
    if action == "hash":
        return {"sha256": result.get("sha256"), "bytes": result.get("bytes")}
    if action == "search":
        return {"count": result.get("count"), "files_scanned": result.get("files_scanned")}
    return {}

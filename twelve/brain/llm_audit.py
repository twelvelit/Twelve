from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

from ..architecture import ModuleSpec


PROMPT_TEMPLATE = """You are auditing one proposed module for a small, local OS-recon agent.
The agent already has a safety layer and a 58-feature neural world model. A module
adds exactly one static expert/oracle and one neural head. It cannot execute
anything by itself and cannot override the sandbox policy.

Decide whether this module is useful, specific and non-redundant. Reject modules
that merely rename an existing head, have no learnable signal, or encourage
unsafe behaviour. Answer with a single JSON object and no markdown.

Module:
{module}

Training evidence (real sandbox outcomes):
{evidence}

Return JSON with keys:
  "useful": boolean,
  "score": number between 0 and 1,
  "reason": short string
"""


@dataclass
class OllamaClient:
    url: str
    timeout: float = 90.0

    def generate(self, prompt: str, model: str) -> str:
        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 160},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url.rstrip("/") + "/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload.get("response") or "")


def build_prompt(module: ModuleSpec, evidence: dict[str, Any]) -> str:
    module_text = json.dumps(module.to_dict(), ensure_ascii=False, indent=2)
    evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)[:6000]
    return PROMPT_TEMPLATE.format(module=module_text, evidence=evidence_text)


def build_evidence(
    head_id: str,
    samples: Iterable[Any],
    *,
    limit: int = 8,
) -> dict[str, Any]:
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    positive_count = 0
    total = 0
    for sample in samples:
        total += 1
        label = float((sample.labels or {}).get(head_id, 0.0))
        if label >= 0.5:
            positive_count += 1
        row = {
            "action": sample.action,
            "target": _short_target(sample.target),
            "kind": sample.target_kind,
            "outcome": _short_outcome(sample.outcome),
            "label": label,
        }
        if label >= 0.5 and len(positives) < limit:
            positives.append(row)
        elif label < 0.5 and len(negatives) < limit:
            negatives.append(row)
    return {
        "samples": total,
        "positive": positive_count,
        "negative": total - positive_count,
        "positive_rate": round(positive_count / total, 4) if total else 0.0,
        "positive_examples": positives,
        "negative_examples": negatives,
    }


def audit_module(
    module: ModuleSpec,
    samples: Iterable[Any],
    *,
    model: str,
    client: Any | None = None,
    extra_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence = build_evidence(module.head_id, samples)
    if extra_evidence:
        evidence = {**evidence, **extra_evidence}
    prompt = build_prompt(module, evidence)
    if client is None:
        return {
            "available": False,
            "used": False,
            "useful": False,
            "score": 0.0,
            "reason": "no LLM client configured",
            "model": model,
            "evidence": evidence,
        }
    try:
        raw = client.generate(prompt, model)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "available": False,
            "used": False,
            "useful": False,
            "score": 0.0,
            "reason": f"LLM unavailable: {type(exc).__name__}: {exc}",
            "model": model,
            "evidence": evidence,
        }
    except Exception as exc:  # a broken audit must not accept the candidate
        return {
            "available": False,
            "used": False,
            "useful": False,
            "score": 0.0,
            "reason": f"{type(exc).__name__}: {exc}",
            "model": model,
            "evidence": evidence,
        }
    parsed = parse_response(raw)
    return {
        "available": True,
        "used": True,
        "useful": bool(parsed.get("useful")),
        "score": float(parsed.get("score", 0.0)),
        "reason": str(parsed.get("reason") or ""),
        "model": model,
        "raw": str(raw)[:2000],
        "evidence": evidence,
    }


def parse_response(raw: Any) -> dict[str, Any]:
    text = str(raw or "").strip()
    if not text:
        return {"useful": False, "score": 0.0, "reason": "empty LLM response"}
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        useful = payload.get("useful")
        if isinstance(useful, str):
            useful = useful.strip().lower() in {"true", "yes", "1"}
        score = payload.get("score", 0.0)
        try:
            score = max(0.0, min(1.0, float(score)))
        except (TypeError, ValueError):
            score = 0.0
        return {
            "useful": bool(useful),
            "score": score,
            "reason": str(payload.get("reason") or ""),
        }
    lowered = text.lower()
    useful = ("useful" in lowered or "accept" in lowered) and "not useful" not in lowered
    return {
        "useful": useful,
        "score": 0.6 if useful else 0.2,
        "reason": text[:240],
    }


def _short_target(target: str) -> str:
    text = str(target or "")
    return text if len(text) <= 90 else text[:87] + "..."


def _short_outcome(outcome: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(outcome, dict):
        return {}
    keys = ("allowed", "bytes", "count", "returncode", "truncated", "error", "reason")
    return {key: outcome.get(key) for key in keys if key in outcome}

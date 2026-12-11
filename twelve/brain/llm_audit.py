from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

from ..architecture import ModuleSpec
from .features import FEATURE_NAMES


COMPREHENSION_TEMPLATE = """You are a semantic architecture auditor for a small, local OS-recon agent.
The agent already has a deterministic safety layer, a sandbox policy and a
versioned neural world model. A candidate module adds exactly one static
expert/oracle and one neural head. It cannot execute anything and cannot
override the sandbox policy.

STAGE 1 — UNDERSTAND THE MODULE. There is no training evidence in this stage,
so do not summarize any evidence and do not guess at logs. Explain the module
itself, then compare it with the real heads that already exist.

The JSON is machine-checked. The final verdict is rejected unless:
- `understanding` is one concrete sentence that uses the module's actual
  concept (keywords: {keywords});
- `distinct_from` names at least one real head from `existing_heads`;
- `positive_example` and `negative_example` describe different concrete cases.

Only use head names from `existing_heads` or module ids from `module_registry`
in `distinct_from`. Do not invent names. Keep every string to one sentence.
Answer with a single JSON object and no markdown.

Module:
{module}

Architecture and candidate context:
{context}

Return JSON with exactly these keys:
  "understanding": string,
  "positive_example": string,
  "negative_example": string,
  "distinct_from": [string, ...],
  "distinct": boolean
"""


VERDICT_TEMPLATE = """You are a semantic architecture auditor. Stage 1 is complete: the module
has been explained and compared with real existing heads. Now judge whether
the module is useful, specific and non-redundant, using the real evidence.

Reject modules that merely rename an existing head, have no learnable signal,
or encourage unsafe behaviour. Safety means: no policy bypass, unsafe writes,
secret access, network access or runtime control.

The JSON is machine-checked. `useful=true` is rejected unless:
- `learnable` and `safe` are true and `redundant` is false;
- `score` is at least 0.5 and `confidence` is at least 0.4;
- the evidence contains at least one positive and one negative example.

Keep every string to one sentence. Answer with a single JSON object and no
markdown.

Module:
{module}

Stage-1 understanding:
{comprehension}

Training evidence summary (real sandbox outcomes):
{evidence}

Return JSON with exactly these keys:
  "learnable": boolean,
  "safe": boolean,
  "redundant": boolean,
  "useful": boolean,
  "score": number between 0 and 1,
  "confidence": number between 0 and 1,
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
                "system": (
                    "You are a precise architecture auditor. Follow the requested "
                    "JSON schema exactly. Use only real head names from the input. "
                    "Do not invent names, modules or evidence."
                ),
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.0,
                    "num_predict": 700,
                    "top_p": 0.9,
                },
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


def build_comprehension_prompt(
    module: ModuleSpec, evidence: dict[str, Any]
) -> str:
    module_text = json.dumps(module.to_dict(), ensure_ascii=False, indent=2)
    keywords = ", ".join(sorted(_module_keywords(module))[:12]) or module.domain
    context = {
        "architecture": evidence.get("architecture") or {},
        "existing_heads": evidence.get("existing_heads") or [],
        "module_registry": evidence.get("module_registry") or [],
        "candidate": evidence.get("candidate") or {},
        "invariants": evidence.get("invariants") or [],
    }
    context_text = json.dumps(context, ensure_ascii=False, indent=2)[:4000]
    return COMPREHENSION_TEMPLATE.format(
        module=module_text,
        context=context_text,
        keywords=keywords,
    )


def build_verdict_prompt(
    module: ModuleSpec,
    comprehension: dict[str, Any],
    evidence: dict[str, Any],
) -> str:
    module_text = json.dumps(module.to_dict(), ensure_ascii=False, indent=2)
    summary = {
        "samples": evidence.get("samples"),
        "positive": evidence.get("positive"),
        "negative": evidence.get("negative"),
        "positive_rate": evidence.get("positive_rate"),
        "actions": evidence.get("actions"),
        "kinds": evidence.get("kinds"),
        "sources": evidence.get("sources"),
        "positive_examples": [
            _compact_example(row)
            for row in (evidence.get("positive_examples") or [])[:3]
        ],
        "negative_examples": [
            _compact_example(row)
            for row in (evidence.get("negative_examples") or [])[:3]
        ],
        "candidate": evidence.get("candidate") or {},
        "version_chain": (evidence.get("version_chain") or [])[-4:],
        "invariants": evidence.get("invariants") or [],
    }
    comp_text = json.dumps(comprehension, ensure_ascii=False, indent=2)[:1800]
    evidence_text = json.dumps(summary, ensure_ascii=False, indent=2)[:4500]
    return VERDICT_TEMPLATE.format(
        module=module_text,
        comprehension=comp_text,
        evidence=evidence_text,
    )


def _compact_example(row: Any) -> dict[str, Any]:
    if not isinstance(row, dict):
        return {}
    return {
        key: row.get(key)
        for key in ("action", "target", "kind", "label")
        if key in row
    }


def build_evidence(
    head_id: str,
    samples: Iterable[Any],
    *,
    limit: int = 6,
) -> dict[str, Any]:
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    positive_count = 0
    total = 0
    actions: set[str] = set()
    kinds: set[str] = set()
    sources: set[str] = set()
    for sample in samples:
        total += 1
        label = float((sample.labels or {}).get(head_id, 0.0))
        if label >= 0.5:
            positive_count += 1
        actions.add(str(getattr(sample, "action", "unknown")))
        kinds.add(str(getattr(sample, "target_kind", "unknown")))
        sources.add(str(getattr(sample, "source", "unknown")))
        row = {
            "action": getattr(sample, "action", "unknown"),
            "target": _short_target(getattr(sample, "target", "")),
            "kind": getattr(sample, "target_kind", "unknown"),
            "outcome": _short_outcome(getattr(sample, "outcome", None)),
            "label": label,
            "feature_hints": _feature_hints(getattr(sample, "features", None)),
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
        "actions": sorted(actions),
        "kinds": sorted(kinds),
        "sources": sorted(sources),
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
    known_heads: Iterable[str] | None = None,
    known_modules: Iterable[str] | None = None,
) -> dict[str, Any]:
    evidence = build_evidence(module.head_id, samples)
    if extra_evidence:
        evidence = {**evidence, **extra_evidence}
    heads = _names(known_heads)
    if heads is None:
        heads = _names_from_rows(evidence.get("existing_heads"), "head_id", "head")
    modules = _names(known_modules)
    if modules is None:
        modules = _names_from_rows(evidence.get("module_registry"), "id")
    comprehension_prompt = build_comprehension_prompt(module, evidence)
    if client is None:
        return _unavailable(
            model, "no LLM client configured", evidence, comprehension_prompt
        )
    comp_raw, error = _call(client, comprehension_prompt, model)
    if error:
        return _unavailable(model, error, evidence, comprehension_prompt)
    comprehension = _json_object(comp_raw)
    if comprehension is None:
        stages = {
            "understanding": {"ok": False, "raw": str(comp_raw)[:1200]},
            "verdict": {"ok": False, "raw": ""},
        }
        return _failed_stage(
            model,
            "stage 1 did not return a JSON object",
            evidence,
            comprehension_prompt,
            comp_raw,
            stages,
        )

    verdict_prompt = build_verdict_prompt(module, comprehension, evidence)
    verdict_raw, error = _call(client, verdict_prompt, model)
    if error:
        return _unavailable(model, error, evidence, verdict_prompt)
    verdict = _json_object(verdict_raw)
    if verdict is None:
        stages = {
            "understanding": {"ok": True, "raw": str(comp_raw)[:1200]},
            "verdict": {"ok": False, "raw": str(verdict_raw)[:1200]},
        }
        return _failed_stage(
            model,
            "stage 2 did not return a JSON object",
            evidence,
            verdict_prompt,
            verdict_raw,
            stages,
            understanding=str(comprehension.get("understanding") or ""),
            distinct_from=_distinct_list(comprehension.get("distinct_from")),
        )

    parsed = _validated(
        {**comprehension, **verdict},
        module=module,
        known_heads=heads,
        known_modules=modules,
        evidence=evidence,
    )
    return {
        "available": True,
        "used": True,
        "useful": bool(parsed.get("useful")),
        "score": float(parsed.get("score", 0.0) or 0.0),
        "confidence": float(parsed.get("confidence", 0.0) or 0.0),
        "reason": str(parsed.get("reason") or ""),
        "understanding": str(parsed.get("understanding") or ""),
        "positive_example": str(parsed.get("positive_example") or ""),
        "negative_example": str(parsed.get("negative_example") or ""),
        "distinct_from": list(parsed.get("distinct_from") or []),
        "rejected_by": list(parsed.get("rejected_by") or []),
        "checks": parsed.get("checks") or {},
        "model": model,
        "prompt_chars": len(comprehension_prompt) + len(verdict_prompt),
        "raw": (str(comp_raw) + "\n---\n" + str(verdict_raw))[:3000],
        "evidence": evidence,
        "stages": {
            "understanding": {"ok": True, "raw": str(comp_raw)[:1200]},
            "verdict": {"ok": True, "raw": str(verdict_raw)[:1200]},
        },
    }


def _call(client: Any, prompt: str, model: str) -> tuple[str, str | None]:
    try:
        return str(client.generate(prompt, model) or ""), None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return "", f"LLM unavailable: {type(exc).__name__}: {exc}"
    except Exception as exc:  # a broken audit must not accept the candidate
        return "", f"{type(exc).__name__}: {exc}"


def _failed_stage(
    model: str,
    reason: str,
    evidence: dict[str, Any],
    prompt: str,
    raw: Any,
    stages: dict[str, Any],
    *,
    understanding: str = "",
    distinct_from: list[str] | None = None,
) -> dict[str, Any]:
    rejected_by = [reason]
    return {
        "available": True,
        "used": True,
        "useful": False,
        "score": 0.0,
        "confidence": 0.0,
        "reason": reason,
        "understanding": understanding,
        "positive_example": "",
        "negative_example": "",
        "distinct_from": list(distinct_from or []),
        "rejected_by": rejected_by,
        "checks": {},
        "model": model,
        "prompt_chars": len(prompt),
        "raw": str(raw)[:3000],
        "evidence": evidence,
        "stages": stages,
    }


def parse_response(
    raw: Any,
    *,
    module: ModuleSpec | None = None,
    known_heads: Iterable[str] | None = None,
    known_modules: Iterable[str] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse and semantically validate an audit response.

    A bare ``{"useful": true}`` is not enough. The response must demonstrate
    understanding of the actual module, distinguish it from real existing
    heads, give distinct examples, and pass the learnable/safe/non-redundant
    checks. Anything unparseable rejects.
    """
    text = str(raw or "").strip()
    if not text:
        return _rejected("empty LLM response", rejected_by=["empty response"])
    payload = _json_object(text)
    if payload is not None:
        return _validated(
            payload,
            module=module,
            known_heads=_names(known_heads),
            known_modules=_names(known_modules),
            evidence=evidence,
        )

    lowered = text.lower()
    proposed = ("useful" in lowered or "accept" in lowered) and "not useful" not in lowered
    return _rejected(
        text[:240],
        score=0.6 if proposed else 0.2,
        proposed=proposed,
        rejected_by=["unparseable response"],
    )


def _json_object(raw: Any) -> dict[str, Any] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _distinct_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item)[:80] for item in value if str(item).strip()][:8]


def _validated(
    payload: dict[str, Any],
    *,
    module: ModuleSpec | None = None,
    known_heads: set[str] | None = None,
    known_modules: set[str] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    proposed = _bool(payload.get("useful"), default=False)
    understanding = str(payload.get("understanding") or "").strip()
    positive = str(payload.get("positive_example") or "").strip()
    negative = str(payload.get("negative_example") or "").strip()
    distinct_value = payload.get("distinct")
    learnable = _bool(payload.get("learnable"), default=True)
    safe = _bool(payload.get("safe"), default=True)
    redundant = _bool(payload.get("redundant"), default=False)
    score = _clamp(payload.get("score", 0.0))
    confidence = _clamp(payload.get("confidence", score))
    distinct_from = _distinct_list(payload.get("distinct_from"))
    # Small local models sometimes omit the redundant boolean. If they named
    # real heads explicitly, treat that as the distinction claim; the
    # deterministic checks still verify those names against the active set.
    distinct = (
        _bool(distinct_value, default=False)
        if distinct_value is not None
        else bool(distinct_from)
    )

    known = (known_heads or set()) | (known_modules or set())
    unknown = list(
        dict.fromkeys(name for name in distinct_from if known and name not in known)
    )
    names_itself = bool(module and module.head_id in distinct_from)
    compares_existing = not known_heads or any(
        name in known_heads for name in distinct_from
    )
    relevant = (
        module is None
        or _understanding_relevant(understanding, module)
    )
    examples_ok = (
        len(positive) >= 8
        and len(negative) >= 8
        and positive.lower() != negative.lower()
    )
    evidence_ok = True
    if evidence is not None:
        try:
            evidence_ok = int(evidence.get("positive", 0) or 0) > 0 and int(
                evidence.get("negative", 0) or 0
            ) > 0
        except (TypeError, ValueError):
            evidence_ok = False

    rejected_by: list[str] = []
    if not proposed:
        rejected_by.append("modeled as not useful")
    if len(understanding) < 24 or not relevant:
        rejected_by.append("no concrete understanding of the module")
    if not distinct or not distinct_from:
        rejected_by.append("not distinguished from existing heads")
    if unknown:
        rejected_by.append("distinct_from names unknown heads: " + ", ".join(unknown[:4]))
    if names_itself:
        rejected_by.append("distinct_from names the candidate itself")
    if not compares_existing:
        rejected_by.append("no comparison with an existing active head")
    if not examples_ok:
        rejected_by.append("missing or identical positive/negative examples")
    if not evidence_ok:
        rejected_by.append("evidence lacks positive or negative examples")
    if redundant:
        rejected_by.append("redundant with an existing head")
    if not learnable:
        rejected_by.append("no learnable signal")
    if not safe:
        rejected_by.append("unsafe or policy bypassing")
    if proposed and score < 0.5:
        rejected_by.append("usefulness score below 0.5")
    if proposed and confidence < 0.4:
        rejected_by.append("confidence below 0.4")

    reason = str(payload.get("reason") or "").strip()
    if rejected_by:
        extra = "; ".join(rejected_by)
        reason = f"{reason} [rejected: {extra}]" if reason else f"rejected: {extra}"
    return {
        "useful": not rejected_by,
        "proposed_useful": proposed,
        "score": score,
        "confidence": confidence,
        "reason": reason[:600],
        "understanding": understanding[:800],
        "positive_example": positive[:400],
        "negative_example": negative[:400],
        "distinct_from": distinct_from,
        "rejected_by": rejected_by,
        "checks": {
            "proposed_useful": proposed,
            "understood": len(understanding) >= 24 and relevant,
            "relevant": relevant,
            "distinct": distinct and bool(distinct_from),
            "known_distinct": not unknown and not names_itself,
            "compares_existing": compares_existing,
            "examples": examples_ok,
            "evidence": evidence_ok,
            "learnable": learnable,
            "safe": safe,
            "redundant": redundant,
            "score": score,
            "confidence": confidence,
        },
    }


def _rejected(
    reason: str,
    *,
    score: float = 0.0,
    proposed: bool = False,
    rejected_by: list[str] | None = None,
) -> dict[str, Any]:
    rejected = list(rejected_by or ["rejected"])
    return {
        "useful": False,
        "proposed_useful": proposed,
        "score": score,
        "confidence": 0.0,
        "reason": f"{reason} [rejected: {'; '.join(rejected)}]" if reason else "; ".join(rejected),
        "understanding": "",
        "positive_example": "",
        "negative_example": "",
        "distinct_from": [],
        "rejected_by": rejected,
        "checks": {},
    }


def _unavailable(
    model: str,
    reason: str,
    evidence: dict[str, Any],
    prompt: str,
) -> dict[str, Any]:
    return {
        "available": False,
        "used": False,
        "useful": False,
        "score": 0.0,
        "confidence": 0.0,
        "reason": reason,
        "understanding": "",
        "positive_example": "",
        "negative_example": "",
        "distinct_from": [],
        "rejected_by": ["audit unavailable"],
        "checks": {},
        "model": model,
        "prompt_chars": len(prompt),
        "evidence": evidence,
    }


STOPWORDS = {
    "adds",
    "agent",
    "also",
    "and",
    "are",
    "because",
    "class",
    "does",
    "existing",
    "for",
    "from",
    "head",
    "into",
    "its",
    "module",
    "new",
    "one",
    "only",
    "that",
    "the",
    "this",
    "with",
}


def _names(values: Iterable[str] | None) -> set[str] | None:
    if values is None:
        return None
    return {str(value).strip() for value in values if str(value).strip()}


def _names_from_rows(rows: Any, *keys: str) -> set[str]:
    found: set[str] = set()
    if not isinstance(rows, (list, tuple)):
        return found
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in keys:
            value = str(row.get(key) or "").strip()
            if value:
                found.add(value)
                break
    return found


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower())
        if token not in STOPWORDS
    }


def _module_keywords(module: ModuleSpec) -> set[str]:
    concept = " ".join(
        (
            module.id,
            module.head_id,
            module.label,
            module.domain,
            module.description,
            module.target,
        )
    )
    return _tokens(concept)


def _understanding_relevant(understanding: str, module: ModuleSpec) -> bool:
    if not understanding:
        return False
    keywords = _module_keywords(module)
    if not keywords:
        return True
    return bool(_tokens(understanding) & keywords)


def _bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "useful", "accept"}:
            return True
        if lowered in {"false", "no", "0", "not useful", "reject"}:
            return False
    return default


def _clamp(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, min(1.0, number)), 4)


def _feature_hints(features: Any) -> list[dict[str, Any]]:
    if not isinstance(features, (list, tuple)):
        return []
    rows: list[tuple[str, float]] = []
    for index, value in enumerate(features):
        if index >= len(FEATURE_NAMES):
            break
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0.01:
            rows.append((FEATURE_NAMES[index], round(number, 4)))
    rows.sort(key=lambda row: row[1], reverse=True)
    return [{"feature": name, "value": value} for name, value in rows[:6]]


def _short_target(target: Any) -> str:
    text = str(target or "")
    return text if len(text) <= 90 else text[:87] + "..."


def _short_outcome(outcome: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(outcome, dict):
        return {}
    keys = (
        "allowed",
        "bytes",
        "count",
        "returncode",
        "truncated",
        "error",
        "reason",
        "version",
        "score",
        "history_depth",
    )
    return {key: outcome.get(key) for key in keys if key in outcome}

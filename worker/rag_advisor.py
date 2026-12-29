"""One-way, tool-free optimization proposals on bounded statistical snapshots."""

import hashlib
import json
import sqlite3
import time

from . import atlas, cache_evidence, profiles, registry, routing, workload_cost
from . import query_stats as stats
from .events import public
from .policy import require

PREFIX = "rag-v1:"
MAX_RUNS = 3
MINIMUM = 5
FIELDS = ("title", "hypothesis", "process", "implementation", "acceptance", "rollback")
ERRORS = (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error)


def signature(pid, sample):
    return (
        PREFIX
        + hashlib.sha256(json.dumps([pid, sample], sort_keys=True).encode()).hexdigest()
    )


def validate(sample):
    require(
        type(sample) is dict
        and set(sample)
        == set(stats.COUNTS) | {"family", "surface", "peak", "repeats", "end"},
        "bad sample",
    )
    require(
        sample["family"] in stats.FAMILIES
        and sample["surface"] in {"mcp", "panel", "launcher", "map"},
        "bad scope",
    )
    for key in (*stats.COUNTS, "repeats", "end"):
        require(
            type(sample[key]) is int and 0 <= sample[key] <= 10**14, "invalid count"
        )
    n = sample["n"]
    require(
        n >= MINIMUM and all(sample[k] <= n for k in (*stats.COUNTS[2:], "repeats")),
        "invalid sample",
    )
    require(
        sample["peak"] is None
        or (type(sample["peak"]) is int and 0 < sample["peak"] <= n),
        "invalid frequency",
    )
    require(
        sample["ms"] >= 5000
        or max(sample[k] for k in ("empty", "insufficient", "busy", "repeats")) >= 3,
        "no evidence",
    )
    return sample


def can_run(e, pid):
    if not (
        e.cfg.agent_rag
        and e.cfg.codex_supervision
        and e.cfg.rag_advisor_until > time.time()
        and e.cfg.codex_included_only_confirmed
        and not e.options()["paused"]
        and not e.archived(pid)
        and registry.permit(e, pid)
    ):
        return False
    a = e.providers.adapters.get("codex")
    if not a or a.billing != "subscription" or e.providers.pool(a)["state"] != "CLOSED":
        return False
    p = profiles.stored(e, pid)[1]
    rule = p.routing.get("research")
    quota, _ = e.providers.quota(a)
    return bool(
        p.lifecycle_stage not in ("ARCHIVED", "PAUSED")
        and (not rule or "codex" in rule.allowed_agents)
        and "codex" in p.role_providers.get("researcher", ["codex"])
        and e.providers.data_allowed({"project": pid}, "codex")
        and (quota is None or quota > max(10, p.quota_reserve_percent))
        and e.providers.usable(a)
    )


def current(e, t):
    atlas.check_policy(e)
    sample = validate(t["rag_sample"])
    pid = t["project"]
    require(
        signature(pid, sample) == t["order_digest"]
        and t["owner"] == t["provider"] == "codex"
        and t["kind"] == t["phase"] == "analyze"
        and not t["paths"]
        and not t["depends_on"]
        and not t.get("static_read")
        and len(t["attempts"]) == 1
        and not routing.changed(e, t)
        and 0 <= time.time() - sample["end"] < 3600
        and can_run(e, pid)
        and not e.db.execute(
            "SELECT 1 FROM signals WHERE id=?", (t["task_id"],)
        ).fetchone(),
        "stale or unauthorized RAG sample",
    )
    return sample


def observed(s):
    if s["family"] == "legacy":
        # These columns are placeholders in the pre-meter aggregate.
        return s | dict.fromkeys(("repeats", "insufficient", "limited"))
    return s


def prompt(e, t):
    s = observed(current(e, t))
    return (
        "Panopticat. Analyze a seven-day aggregate of local RAG retrieval. No tools, no files, no actions. "
        "n=observations, ms=sum of elapsed milliseconds (not CPU or savings), empty=no hits, insufficient=no supported answer, "
        "limited=partial, busy=NPU busy, npu=NPU used, cached=embedding cache hits, repeats=duplicate normalized queries beyond first, peak=highest single frequency. "
        "If family=legacy these are historical MCP STAGES, not end-user queries. Topic, duplicate frequency and all null metrics are UNKNOWN. Never report them as zero. "
        "No causal or token savings claims. Compare two options and propose the lowest-risk measurable experiment. "
        "Write a concrete technical specification in Russian. Preserve isolation, citations, revision checks, offline fallback, 2GB RAM and independent review. "
        "No raw queries or new paid APIs. Include benchmark, quality guardrails and rollback. "
        "Return a single JSON object only. Exactly six nonempty plain single-line strings, no markdown, links, angle brackets or inequality signs: "
        "title (<=110 chars), hypothesis, process, implementation, acceptance, rollback (each <=600 chars). "
        "Data: "
        + json.dumps({k: v for k, v in s.items() if k != "end"}, sort_keys=True)
    )


def validate_spec(spec):
    require(type(spec) is dict and set(spec) == set(FIELDS), "invalid specification")
    for k, v in spec.items():
        require(
            type(v) is str
            and 4 <= len(v.strip()) <= len(v) <= (110 if k == "title" else 600)
            and v.isprintable()
            and public(v) == v
            and not any(x in v for x in ("<", ">", "://", "/home/")),
            "invalid specification text",
        )


def proposal(t):
    """The input signature alone cannot identify the resulting six-field proposal."""
    from . import lab_registry as reg

    sample = validate(t["rag_sample"])
    validate_spec(t["rag_spec"])
    digest = signature(t["project"], sample)
    require(digest == t["order_digest"], "sample mismatch")
    return reg.sha(
        reg.encode(["rag-spec-v1", t["project"], t["task_id"], digest, t["rag_spec"]])
    )


def finish(e, t, result):
    current(e, t)
    spec = {k: v for k, v in result.items() if k != "_usage"}
    validate_spec(spec)
    t["rag_spec"] = spec
    t["rag_proposal"] = proposal(t)
    return {
        "summary": "ТЗ по оптимизации RAG · " + spec["title"],
        "_usage": result.get("_usage", {}),
    }


def jobs(e, since):
    return [
        json.loads(row[0])
        for row in e.db.execute(
            """SELECT body FROM jobs
      WHERE json_extract(body,'$.rag_sample') IS NOT NULL AND json_extract(body,'$.created')>=?
      ORDER BY json_extract(body,'$.created') DESC LIMIT 20""",
            (since,),
        )
    ]


def tick(e):
    if not e.daemon:
        return
    now = time.time()
    if getattr(e, "rag_next", 0) > now:
        return
    e.rag_next = now + 60
    try:
        stats.prune(e)
        e.rag_state = schedule(e, now)
    except ERRORS:
        e.rag_state = "ERROR"


def schedule(e, now):
    if (
        not e.cfg.agent_rag
        or not e.cfg.codex_supervision
        or now >= e.cfg.rag_advisor_until
    ):
        return "OFF"
    if e.options()["paused"]:
        return "PAUSED"
    history = jobs(e, now - 14 * stats.DAY)
    if len(history) >= MAX_RUNS:
        return "LIMIT"
    if history and history[0]["created"] > now - stats.DAY:
        return "COOLDOWN"
    if (
        e.live
        or e.db.execute(
            """SELECT 1 FROM jobs WHERE json_extract(body,'$.status') IN ('RUNNING','QUEUED','APPLYING','CREATED') LIMIT 1"""
        ).fetchone()
    ):
        return "BUSY"
    from .engine import Job
    from .order_fallback import request_id

    candidates = []
    for row in stats.rows(e) + stats.legacy(e):
        pid = row["project"]
        if row["local"] or any(
            t["project"] == pid and t["rag_sample"]["family"] == row["family"]
            for t in history
        ):
            continue
        sample = {k: v for k, v in row.items() if k not in ("project", "local")} | {
            "end": int(now)
        }
        try:
            validate(sample)
        except (ValueError, TypeError):
            continue
        candidates.append((pid, sample))
    # Prefer frequent new requests to legacy stage aggregates. Latency breaks ties.
    for pid, s in sorted(
        candidates,
        key=lambda x: (x[1]["family"] == "legacy", -x[1]["n"], -x[1]["ms"], x[0]),
    ):
        try:
            if not can_run(e, pid):
                continue
            sig = signature(pid, s)
            job = Job(
                project=pid,
                provider="codex",
                role="researcher",
                category="research",
                kind="analyze",
                task="Panopticat · Codex · ТЗ по оптимизации RAG",
                criteria=[
                    "Estimate improvements from aggregate metrics only. No tools."
                ],
                priority=-5,
                complexity="small",
                request_id=request_id(sig),
            )
            e.submit(job, order_digest=sig, rag_sample=s)
            return "QUEUED"
        except ERRORS:
            continue
    return "RESTRICTED" if candidates else "OBSERVING"


def dashboard(e, *, history=None):
    now = time.time()
    allowed = {r[0] for r in e.db.execute("SELECT id FROM registry WHERE archived=0")}
    since = now - 14 * stats.DAY
    if history is None:
        history = jobs(e, since)
    else:
        # Input is newest row first. Preserve SQLite's original rowid tie order.
        history = sorted(
            (
                t
                for t in reversed(history)
                if t.get("rag_sample") is not None and t["created"] >= since
            ),
            key=lambda t: t["created"],
            reverse=True,
        )[:20]
    reports = []
    for t in history:
        if t["project"] not in allowed:
            continue
        # A legacy or damaged row still counts against the pilot budget, but
        # must neither break the monitor nor turn into a manufactured sample.
        try:
            sample = observed(validate(t["rag_sample"]))
        except (ValueError, KeyError, TypeError):
            continue
        version = None
        trial_proposal = None
        if t["status"] == "COMPLETED":
            try:
                digest = proposal(t)
                if t.get("rag_proposal") == digest and not t.get("cleaned"):
                    trial_proposal = digest
                if (
                    sample["surface"] == "mcp"
                    and t.get("rag_proposal", digest) == digest
                ):
                    version = digest
            except ERRORS:
                pass
        reports.append(
            {
                "project": t["project"],
                "task": t["task_id"],
                "at": t["created"],
                "status": t["status"],
                "sample": sample,
                "proposal": version,
                "trial_proposal": trial_proposal,
                "spec": t.get("rag_spec") if t["status"] == "COMPLETED" else None,
                **workload_cost.advisor_cost(t),
            }
        )
    return {
        "reference_set": cache_evidence.reference(),
        "cache_replay": cache_evidence.published(),
        "until": e.cfg.rag_advisor_until,
        "minimum": MINIMUM,
        "max": MAX_RUNS,
        "used": len(history),
        "state": getattr(e, "rag_state", "OBSERVING")
        if e.cfg.rag_advisor_until > now and e.cfg.codex_supervision
        else "OFF",
        "meter_error": getattr(e, "rag_meter_error", False),
        "rows": [r for r in stats.rows(e) if r["project"] in allowed],
        "reports": reports,
    }

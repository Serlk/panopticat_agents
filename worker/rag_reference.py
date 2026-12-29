"""Operator references to archived synthetic evidence. No review or deploy authority."""

import asyncio
import json
import re
import sqlite3
import time
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    admin,
    cache_evidence,
    memory,
    order_fallback,
    profiles,
    rag_advisor,
    trees,
)
from . import lab_registry as reg
from .policy import Strict, require
from .store import bounded_writer

KIND = "rag_reference"
LIMIT = 32


class RequestData(Strict):
    action: Literal["inspect", "attach", "withdraw"]
    proposal: reg.Digest
    reference: reg.Digest
    version: int = Field(default=0, ge=0, le=LIMIT)
    confirmed: bool = False
    receipt: reg.Digest | None = None


def authorized_proposal(e, pid, task, proposal, *, attaching=False, mcp=False):
    require(e.cfg.agent_rag and re.fullmatch("[a-f0-9]{32}", task), "inactive")
    ns = reg.scope(e, pid)
    t = e.get(task)
    p = e.project(pid)
    profile = profiles.stored(e, pid)[1]
    rule = profile.routing.get("research")
    require(
        (not rule or "codex" in rule.allowed_agents)
        and t["project"] == pid
        and t["task_id"] == task
        and ns == reg.sha(reg.encode([pid, t["history_binding"]]))
        and admin.identity(p.root) == t["history_binding"]
        and str(p.root) == t["root"]
        and trees.digest(sorted(p.exclude)) == t["history_policy"]
        and profile.lifecycle_stage not in ("ARCHIVED", "PAUSED")
        and "codex" in profile.role_providers.get("researcher", ["codex"])
        and e.providers.data_allowed(t, "codex")
        and (not attaching or not t.get("cleaned"))
        and t["status"] == "COMPLETED"
        and t["kind"] == t["phase"] == "analyze"
        and t["provider"] == t["owner"] == "codex"
        and t["role"] == "researcher"
        and len(t["attempts"]) == 1
        and not (t["paths"] or t["depends_on"] or t.get("changed") or t.get("authors"))
        and (not mcp or t["rag_sample"]["surface"] == "mcp")
        and proposal == rag_advisor.proposal(t)
        and order_fallback.lookup(e, pid, t["order_digest"]) == t,
        "proposal changed",
    )
    row = e.db.execute(
        """SELECT sanitized_payload FROM events WHERE project_id=? AND task_id=?
        AND event_type='RAG_OPTIMIZATION_READY' AND source='orchestrator'
        AND dedupe=?""",
        (pid, task, task + ":" + str(len(t["history"]) - 1) + ":spec"),
    ).fetchone()
    require(row and t["history"][-1][1] == "COMPLETED", "missing completion")
    recorded = json.loads(row[0]).get("replay", {}).get("proposal")
    require(
        recorded == t.get("rag_proposal") and recorded in (None, proposal),
        "proposal invalidated",
    )
    return ns, t["order_digest"], recorded is not None, bool(t.get("cleaned"))


def scope(e, pid, task, op):
    require(op.reference == cache_evidence.reference(), "reference changed")
    return authorized_proposal(
        e, pid, task, op.proposal, attaching=op.action == "attach", mcp=True
    )


def latest(e, ns, task):
    row = e.db.execute(
        """SELECT version,digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=?
           ORDER BY version DESC LIMIT 1""",
        (ns, KIND, task),
    ).fetchone()
    if not row:
        return None
    version, digest, body = row
    obj = json.loads(body, object_pairs_hook=reg.unique)
    require(
        obj["version"] == version
        and obj["digest"] == digest
        and obj["id"] == task
        and obj["status"] in ("ATTACHED", "WITHDRAWN"),
        "invalid receipt",
    )
    return obj


def receipt(ns, meta):
    return reg.encode({"kind": KIND, "scope": ns, "meta": meta})


def view(obj, op, sealed, available, cleaned):
    result = {
        "version": 0,
        "state": "UNLINKED",
        "mode": "SHADOW",
        "origin": "SEALED" if sealed else "LEGACY",
        "review": "INDEPENDENT_REVIEW_REQUIRED",
        "proposal": op.proposal,
        "reference": op.reference,
        "available": available,
    }
    if obj:
        state = obj["status"]
        if state == "ATTACHED" and (
            obj["proposal"] != op.proposal or obj["reference"] != op.reference
        ):
            state = "STALE"
        result.update(
            version=obj["version"],
            state=state,
            at=obj["created"],
            digest=obj["digest"],
            linked_reference=obj["reference"],
        )
    result["can_attach"] = (
        not cleaned
        and available
        and result["version"] < LIMIT
        and result["state"] in ("UNLINKED", "WITHDRAWN")
    )
    return result


async def execute(e, pid, task, op, authorize):
    # Bound concurrent reads and serialize the rare writes, including blob creation.
    if not hasattr(e, "rag_reference_lock"):
        e.rag_reference_lock = asyncio.Lock()
        e.rag_reference_pending = 0
    require(e.rag_reference_pending < 8, "busy")
    e.rag_reference_pending += 1
    try:
        async with e.rag_reference_lock:
            return await compare(e, pid, task, op, authorize)
    finally:
        e.rag_reference_pending -= 1


async def compare(e, pid, task, op, authorize):
    authorize()
    e.assert_current()
    bound = scope(e, pid, task, op)
    ns, sample, sealed, cleaned = bound
    old = latest(e, ns, task)
    if old:
        raw = await memory.bounded_read(reg.read, e.root, ns, old["digest"])
        require(
            raw == receipt(ns, {k: v for k, v in old.items() if k != "digest"})
            and old["project"] == pid
            and old["mode"] == "SHADOW",
            "receipt mismatch",
        )
    version = old["version"] if old else 0
    target = {"attach": "ATTACHED", "withdraw": "WITHDRAWN"}.get(op.action)
    withdrawing = target == "WITHDRAWN"
    require(
        withdrawing == (op.receipt is not None), "withdrawal needs the recorded receipt"
    )
    if target:
        require(op.confirmed, "confirmation required")
        duplicate = version == op.version + 1 and old["status"] == target
        if duplicate:
            require(
                old["previous"] == op.receipt
                if withdrawing
                else old["proposal"] == op.proposal
                and old["reference"] == op.reference,
                "different action",
            )
        else:
            require(op.version == version < LIMIT, "stale version")
            if withdrawing:
                require(
                    old and old["status"] == "ATTACHED" and old["digest"] == op.receipt,
                    "wrong receipt",
                )
            else:
                require(
                    not old or old["status"] == "WITHDRAWN",
                    "withdraw previous reference first",
                )
    else:
        require(not op.confirmed and op.version == 0, "unexpected confirmation")
        duplicate = False

    available = False

    async def preflight():
        nonlocal available
        # A broken or superseded report must never prevent revoking a verified link.
        report = await memory.bounded_read(cache_evidence.recount)
        available = bool(report and report["reference"] == op.reference)
        require(target != "ATTACHED" or available, "missing evidence")

    def current():
        authorize()
        e.assert_current()
        require(scope(e, pid, task, op) == bound, "scope changed")
        require(latest(e, ns, task) == old, "changed reference")

    await preflight()
    current()
    if not target or duplicate:
        return view(old, op, sealed, available, cleaned)

    meta = {
        "id": task,
        "version": op.version + 1,
        "status": target,
        "created": time.time(),
        "project": pid,
        "sample": sample,
        "proposal": op.proposal,
        "reference": op.reference,
        "reports": dict(cache_evidence.PINS),
        "previous": old["digest"] if old else None,
        "actor": "control",
        "mode": "SHADOW",
        "origin": "SEALED" if sealed else "LEGACY",
        "review": "INDEPENDENT_REVIEW_REQUIRED",
    }
    if withdrawing:
        for key in ("sample", "proposal", "reference", "reports", "origin"):
            meta[key] = old[key]
    digest = await memory.bounded_read(reg.put, e.root, ns, receipt(ns, meta))

    async def verify_artifacts():
        await preflight()
        # The writer may have waited while files were replaced or removed.
        await memory.bounded_read(reg.read, e.root, ns, digest)
        if old:
            await memory.bounded_read(reg.read, e.root, ns, old["digest"])

    async with bounded_writer(e, preflight=verify_artifacts):
        current()
        obj = meta | {"digest": digest}
        reg.register(e, pid, ns, KIND, obj)
    return view(obj, op, sealed, available, cleaned)


class Archive(Strict):
    trial: Literal["cpu", "npu"] | None = None
    project: str = Field(default="", max_length=128)
    before: int = Field(default=2**53 - 1, ge=1, le=2**53 - 1)


def archive(e, query):
    """Bounded keyset page outside the advisor's 14-day scheduling window."""
    e.assert_current()
    require(e.cfg.agent_rag, "RAG disabled")
    if query.trial:
        from .mcp_experiment import KINDS

        page = e.db.execute(
            """
        SELECT h.seq,h.scope,h.id,j.project,j.body FROM lab_history h
        JOIN jobs j ON j.id=h.id
        WHERE h.kind IN ('mcp_trial_cpu','mcp_trial_npu') AND h.kind=? AND h.version=1 AND h.seq<?
        AND (?='' OR j.project=?) ORDER BY h.seq DESC LIMIT 11""",
            (KINDS[query.trial], query.before, query.project, query.project),
        ).fetchall()
    else:
        page = e.db.execute(
            """
        SELECT h.seq,h.scope,h.id,j.project,j.body FROM lab_history h
        JOIN jobs j ON j.id=h.id
        WHERE h.kind='rag_reference' AND h.status='ATTACHED' AND h.seq<?
        AND (?='' OR j.project=?) AND NOT EXISTS (
            SELECT 1 FROM lab_objects o WHERE o.scope=h.scope AND o.kind=h.kind
            AND o.id=h.id AND o.version>h.version)
        ORDER BY h.seq DESC LIMIT 11""",
            (query.before, query.project, query.project),
        ).fetchall()
    rows = []
    for seq, ns, task, pid, body in page[:10]:
        try:
            t = json.loads(body)
            op = RequestData(
                action="inspect",
                proposal=rag_advisor.proposal(t),
                reference=cache_evidence.reference(),
            )
            if query.trial:
                identity, _, sealed, _ = scope(e, pid, task, op)
                if not sealed or identity != ns:
                    continue
            else:
                obj = latest(e, ns, task)
                if (
                    not obj
                    or obj["status"] != "ATTACHED"
                    or scope(e, pid, task, op)[0] != ns
                ):
                    continue
            rows.append(
                {
                    "task": task,
                    "project": pid,
                    "title": t["rag_spec"]["title"],
                    "proposal": op.proposal,
                }
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            RuntimeError,
            OSError,
        ):
            continue
    return {"rows": rows, "before": page[9][0] if len(page) > 10 else None}


def mount(app, e, auth, config):
    @app.post("/api/advisor/references")
    async def listing(r: Request):
        auth.check(r, True)
        try:
            query = Archive.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            auth.check(r, True)
            config()
            return archive(e, query)
        except (ValueError, TypeError, RuntimeError, OSError, sqlite3.Error):
            raise HTTPException(409, "Unavailable experiment references") from None

    @app.post("/api/advisor/{pid}/{task}/reference")
    async def change(pid: str, task: str, r: Request):
        def authorize():
            auth.check(r, True)
            config()

        authorize()
        try:
            op = RequestData.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            return await execute(e, pid, task, op, authorize)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            RuntimeError,
            OSError,
            sqlite3.Error,
            OverflowError,
        ):
            raise HTTPException(409, "Unavailable experiment reference") from None

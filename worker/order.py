"""Read-only findings, reversible operator decisions and optional local triage."""

import hashlib
import json
import time
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import board, local_order, profiles
from .engine import Job
from .policy import Strict, require


class Decision(Strict):
    project: str = Field(min_length=1, max_length=128)
    action: Literal["accept", "undo", "triage"]
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    decision_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def findings(e, project):
    """Only registered, unlaunched manual cards. Compare inside one project."""
    rows = e.db.execute(
        """SELECT id,version,body FROM cards WHERE project=? AND job_id IS NULL
        AND json_extract(body,'$.source')='manual'
        AND json_extract(body,'$.status') NOT IN ('CANCELLED','COMPLETED')
        ORDER BY id LIMIT 501""",
        (project,),
    ).fetchall()
    marked = {
        x[0]
        for x in e.db.execute(
            """SELECT d.digest FROM order_decisions d
        WHERE d.project=? AND d.kind='duplicate' AND d.inverse IS NULL
        AND NOT EXISTS (SELECT 1 FROM order_decisions u WHERE u.inverse=d.id)""",
            (project,),
        )
    }
    seen = {}
    out = []
    for row in rows[:500]:
        x = json.loads(row["body"])
        title = x["title"]
        short = " ".join(title.split())
        key = short.casefold()
        item = {
            "card": row["id"],
            "version": row["version"],
            "status": x["status"],
            "updated": x["updated"],
        }

        def add(kind, item=item, **extra):
            data = dict(item, kind=kind, **extra)
            h = digest([project, data])
            out.append(dict(data, digest=h, marked=h in marked))

        if short and title != short:
            add("title", before=title, after=short)
        if key in seen:
            add("duplicate", related=seen[key][0], related_version=seen[key][1])
        else:
            seen[key] = (row["id"], row["version"])
        if not x.get("criteria", "").strip():
            add("criteria")
        if x["status"] == "READY" and x["owner"] == "unassigned":
            add("owner")
        if x["status"] == "BLOCKED":
            add("blocked")
    return out, len(rows) > 500


def execution_signals(e, project):
    """Rank observed states only. Never feed an earlier triage job back to itself."""
    rows = e.db.execute(
        """
        SELECT id, json_extract(body,'$.status') AS state,
        json_extract(body,'$.updated') AS at_time,
        json_extract(body,'$.result_revision') AS revision
        FROM jobs WHERE project=? AND json_extract(body,'$.triage') IS NULL
        AND json_extract(body,'$.order_digest') IS NULL
        AND NOT coalesce(json_extract(body,'$.cleaned'),0)
        AND (json_extract(body,'$.status') IN ('WAITING_FOR_PROVIDER','REVIEW_PENDING')
            OR (json_extract(body,'$.status')='FAILED' AND json_extract(body,'$.retry_id') IS NULL))
        UNION ALL
        SELECT id, 'STALE', json_extract(body,'$.updated'),NULL FROM cards
        WHERE project=? AND job_id IS NULL AND json_extract(body,'$.source')='codex'
        AND json_extract(body,'$.status')='RUNNING' AND json_extract(body,'$.updated')<?
        ORDER BY at_time DESC LIMIT 40
    """,
        (project, project, time.time() - 300),
    )
    flags = {
        "WAITING_FOR_PROVIDER": "waiting",
        "REVIEW_PENDING": "review",
        "FAILED": "failed",
        "STALE": "stale",
    }
    return [
        {
            "execution": True,
            "card": key,
            "status": state,
            "kind": flags[state],
            "updated": at,
            "marked": False,
            "digest": digest([project, key, state, at, revision]),
        }
        for key, state, at, revision in rows
    ]


def report(e, project):
    board.active(e, project)
    items, truncated = findings(e, project)
    items = execution_signals(e, project) + items
    history = [
        dict(r)
        for r in e.db.execute(
            """SELECT d.id,d.card,d.kind,d.at,d.digest,d.inverse,
        d.version,d.previous,d.replacement,
        EXISTS(SELECT 1 FROM order_decisions u WHERE u.inverse=d.id) undone
        FROM order_decisions d WHERE project=? ORDER BY at DESC LIMIT 50""",
            (project,),
        )
    ]
    current = {x["digest"] for x in items if x["marked"]}
    for row in history:
        x = board.lookup(e, row["card"])
        row["can_undo"] = bool(
            not row["inverse"]
            and not row["undone"]
            and x
            and x["version"] == row["version"]
            and (
                row["digest"] in current
                if row["kind"] == "duplicate"
                else x["title"] == row["replacement"]
            )
        )
    pending = [x for x in items if not x["marked"]][:40]
    ages = [max(0, int((time.time() - x["updated"]) / 86400)) for x in pending]
    signature = digest([project, [x["digest"] for x in pending], ages])
    record = e.db.execute(
        """SELECT body FROM jobs WHERE project=? AND json_extract(body,'$.triage.signature')=?
        ORDER BY rowid DESC LIMIT 1""",
        (project, signature),
    ).fetchone()
    latest = json.loads(record[0]) if record else None
    advice = None
    if latest:
        advice = {
            "task": latest["task_id"],
            "status": latest["status"],
            "at": latest["updated"],
            "recommendations": latest.get("recommendations", [])
            if latest["status"] == "COMPLETED"
            else [],
        }
    return {
        "items": items,
        "history": history,
        "truncated": truncated,
        "signature": signature,
        "ages": ages,
        "advice": advice,
        "local": local_order.report(e, project),
    }


def triage(e, d):
    prior = e.db.execute(
        "SELECT task FROM dispatch_requests WHERE project=? AND request_id=?",
        (d.project, d.request_id),
    ).fetchone()
    if prior:
        task = e.get(prior["task"])
        require(
            task["project"] == d.project
            and task.get("triage", {}).get("signature") == d.digest,
            "conflicting request",
        )
        return {"task": prior["task"]}
    result = report(e, d.project)
    require(result["signature"] == d.digest, "stale snapshot")
    old = result["advice"]
    if old and old["status"] not in ("FAILED", "CANCELLED"):
        return {"task": old["task"]}
    items = [x for x in result["items"] if not x["marked"]][:40]
    require(items and e.providers.strata_allowed(d.project), "local access required")
    require(
        all(
            x["status"]
            in {
                "READY",
                "CREATED",
                "IN_PROGRESS",
                "BLOCKED",
                "STALE",
                "FAILED",
                "WAITING_FOR_PROVIDER",
                "REVIEW_PENDING",
            }
            for x in items
        ),
        "invalid stage",
    )
    # Keep identifiers local. The model may only rank the numbered observations.
    snapshot = {
        "signature": d.digest,
        "keys": [x["digest"] for x in items],
        "rows": [
            {
                "index": i,
                "flag": x["kind"],
                "stage": x["status"],
                "age_days": result["ages"][i],
            }
            for i, x in enumerate(items)
        ],
    }
    job = Job(
        project=d.project,
        provider="strata",
        kind="analyze",
        role="researcher",
        category="research",
        priority=-5,
        task="Panopticat · triage " + d.digest[:12],
        criteria=["Prioritize observed planning issues"],
        local_only=True,
        request_id=d.request_id,
    )
    return {"task": e.submit(job, triage=snapshot)["task_id"]}


def decide(e, d):
    from .center import Action

    require((d.action == "undo") == bool(d.decision_id), "invalid decision")
    if d.action == "triage":
        return triage(e, d)
    with e.transaction():
        prior = e.db.execute(
            "SELECT * FROM order_decisions WHERE id=?", (d.request_id,)
        ).fetchone()
        if prior:
            require(
                prior["project"] == d.project
                and prior["digest"] == d.digest
                and prior["inverse"] == d.decision_id,
                "request conflict",
            )
            return {"id": d.request_id}
        board.active(e, d.project)
        require(
            profiles.stored(e, d.project)[1].lifecycle_stage
            not in ("ARCHIVED", "PAUSED"),
            "inactive",
        )
        item = next(
            (x for x in findings(e, d.project)[0] if x["digest"] == d.digest), None
        )
        inverse = None
        if d.action == "undo":
            row = e.db.execute(
                """SELECT * FROM order_decisions d WHERE digest=? AND project=? AND id=? AND inverse IS NULL
                AND NOT EXISTS (SELECT 1 FROM order_decisions u WHERE u.inverse=d.id)""",
                (d.digest, d.project, d.decision_id),
            ).fetchone()
            require(row, "no matching decision")
            inverse = row["id"]
            card, kind, version = row["card"], row["kind"], row["version"]
            previous, replacement = row["replacement"], row["previous"]
            require(kind == "title" or (item and item["marked"]), "stale relation")
        else:
            require(
                item and item["kind"] in ("title", "duplicate") and not item["marked"],
                "stale suggestion",
            )
            card, kind, version = item["card"], item["kind"], item["version"]
            previous, replacement = item.get("before"), item.get("after")
        x = board.lookup(e, card)
        require(
            x
            and x["source"] == "manual"
            and x["project"] == d.project
            and x["version"] == version,
            "stale card",
        )
        if kind == "title":
            require(x["title"] == previous, "changed title")
            fields = {k: x[k] for k in board.Card.model_fields if k in x}
            a = Action(
                action="card_update",
                id=card,
                version=version,
                card=board.Card(**(fields | {"title": replacement})),
            )
            board.persist(e, board.prepare(e, a))
            version += 1
        e.db.execute(
            "INSERT INTO order_decisions VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                d.request_id,
                d.project,
                d.digest,
                card,
                kind,
                version,
                previous,
                replacement,
                inverse,
                time.time(),
            ),
        )
        e.emit(
            "ORDER_UNDONE" if inverse else "ORDER_ACCEPTED",
            x,
            source="web",
            agent="board",
            payload={"kind": kind, "decision": d.request_id},
        )
        return {"id": d.request_id}


def mount(app, e, auth, config):
    @app.get("/api/order/local/status")
    async def local_status(r: Request):
        auth.check(r)
        config()
        return local_order.status(e)

    @app.get("/api/order/{project}")
    async def get_order(project: str, r: Request):
        auth.check(r)
        config()
        try:
            return report(e, project)
        except (ValueError, KeyError) as err:
            raise HTTPException(404, "inactive project") from err

    @app.post("/api/order")
    async def post_order(r: Request, d: Decision):
        auth.check(r, True)
        config()
        try:
            return decide(e, d)
        except (ValueError, KeyError, OSError) as err:
            raise HTTPException(409, "decision no longer valid") from err

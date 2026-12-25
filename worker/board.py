"""Non-executable planning data and observation projections in the orchestrator DB."""

import json
import time
import uuid
from typing import Literal

from pydantic import Field

from . import profiles
from .engine import Job
from .events import public, tag
from .policy import Strict, require


class Card(Strict):
    milestone: str | None = Field(default=None, max_length=100)
    title: str = Field(min_length=1, max_length=240)
    criteria: str = Field(default="", max_length=1000)
    owner: Literal["unassigned", "kimi", "codex"] = "unassigned"
    status: Literal[
        "CREATED", "READY", "IN_PROGRESS", "BLOCKED", "COMPLETED", "CANCELLED"
    ] = "CREATED"
    priority: int = Field(default=0, ge=-5, le=5)
    parent_id: str | None = Field(default=None, max_length=64)


def lookup(e, i):
    row = e.db.execute(
        "SELECT * FROM cards WHERE id=? AND job_id IS NULL", (i,)
    ).fetchone()
    if row:
        return dict(
            json.loads(row["body"]),
            task_id=i,
            project=row["project"],
            version=row["version"],
        )


def save(e, x):
    e.db.execute(
        """INSERT INTO cards(id,project,body,version) VALUES(?,?,?,1)
      ON CONFLICT(id) DO UPDATE SET body=excluded.body,version=version+1""",
        (x["task_id"], x["project"], json.dumps(x)),
    )


def active(e, pid):
    row = e.db.execute(
        "SELECT root FROM registry WHERE id=? AND archived=0", (pid,)
    ).fetchone()
    require(row, "invalid project")
    return row[0]


def edit(e, a):
    with e.transaction():
        now = time.time()
        creating = a.action == "card_create"
        if creating:
            identifier = "card-" + (a.request_id or uuid.uuid4().hex)
            if a.request_id:
                existing = e.db.execute(
                    "SELECT project,body FROM cards WHERE id=?", (identifier,)
                ).fetchone()
                if existing:
                    require(
                        existing["project"] == a.id
                        and a.card
                        and all(
                            json.loads(existing["body"]).get(k) == v
                            for k, v in a.card.model_dump().items()
                        ),
                        "duplicate request",
                    )
                    return
            x = {
                "task_id": identifier,
                "project": a.id,
                "source": "manual",
                "created": now,
                "history": [],
                "status": None,
            }
        else:
            x = lookup(e, a.id)
            require(
                x and x["source"] == "manual" and x["version"] == a.version,
                "stale card",
            )
        pid = x["project"]
        root = active(e, pid)
        fields = a.card
        require(
            fields
            and fields.title.strip()
            and all(public(v) == v for v in (fields.title, fields.criteria)),
            "unsafe content",
        )
        if fields.milestone:
            info = json.loads(
                e.db.execute("SELECT info FROM registry WHERE id=?", (pid,)).fetchone()[
                    0
                ]
            )
            require(fields.milestone in info["milestones"], "unknown milestone")
        if fields.owner == "kimi":
            require(
                pid in e.cfg.allowed_projects
                and str(e.project(pid).root) == root
                and profiles.stored(e, pid)[1].kimi_enabled,
                "not allowed",
            )
        if not creating:
            require(fields.parent_id == x.get("parent_id"), "immutable parent")
        elif fields.parent_id:
            parent = lookup(e, fields.parent_id)
            if not parent:
                parent = e.task(fields.parent_id)
            require(parent["project"] == pid, "foreign parent")
        if fields.status != x["status"]:
            x["history"].append([now, fields.status])
        x.update(**fields.model_dump(), updated=now)
        save(e, x)
        e.emit(
            "CARD_CREATED" if creating else "CARD_UPDATED",
            x,
            source="web",
            agent="board",
            payload={"status": x["status"]},
        )


def dispatch(e, a):
    x = lookup(e, a.id)
    require(
        x
        and x["source"] == "manual"
        and x["version"] == a.version
        and x["owner"] == "kimi"
        and x["status"] == "READY"
        and x["criteria"].strip(),
        "not ready",
    )
    pid = x["project"]
    require(active(e, pid) == str(e.project(pid).root), "project mismatch")
    require(profiles.stored(e, pid)[1].kimi_enabled, "delegation disabled")
    opts = e.options()
    require(
        not opts["paused"]
        and not opts["pause_kimi"]
        and not opts["force_codex"]
        and e.availability()["state"] == "CLOSED",
        "not available",
    )
    e.submit(
        Job(
            project=pid,
            task=x["title"],
            criteria=[x["criteria"]],
            mode="SAFE",
            milestone=x.get("milestone"),
        ),
        card=x,
    )


def observe(e, pid, sid, turn, kind, tool):
    if not sid or not turn:
        return None
    root = e.db.execute("SELECT root FROM registry WHERE id=?", (pid,)).fetchone()[0]
    key = "turn-" + tag([root, sid, turn])
    x = lookup(e, key)
    now = time.time()
    if not x:
        if kind != "TURN_STARTED":
            return None
        x = {
            "task_id": key,
            "source": "codex",
            "project": pid,
            "owner": "codex",
            "session": sid,
            "created": now,
            "title": "Codex · "
            + time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
            + " · "
            + key[-5:],
            "status": "RUNNING",
            "history": [[now, "RUNNING"]],
        }
    elif x["status"] != "RUNNING" or kind == "TURN_STARTED":
        return x
    status = {
        "TURN_COMPLETED": "COMPLETED",
        "INTERRUPTED": "CANCELLED",
        "TASK_FAILED": "FAILED",
    }.get(kind)
    if status:
        x["status"] = status
        x["history"].append([now, status])
    x.update(
        updated=now,
        execution_time=now - x["created"],
        summary=kind + (" · " + tool if tool else ""),
    )
    save(e, x)
    return x


def project_tasks(e, workers, project=None):
    links = {}
    parents = {}
    cards = []
    visible = {w["task_id"] for w in workers}
    query = "SELECT * FROM cards"
    params = ()
    if project is not None:
        query += " WHERE project=?"
        params = (project,)
    for row in e.db.execute(query + " ORDER BY rowid DESC", params):
        x = json.loads(row["body"])
        if row["job_id"]:
            job = e.get(row["job_id"])
            seen = set()
            while job["task_id"] not in seen:
                key = job["task_id"]
                seen.add(key)
                parents[key] = x.get("parent_id")
                if not job.get("retry_id"):
                    break
                job = e.get(job["retry_id"])
            links[row["id"]] = key
            if key in visible:
                continue
            # Cleanup removes execution material. Keep a read-only planning receipt.
            x.update(
                task_id=key,
                source="receipt",
                status=job["status"],
                updated=job["updated"],
                history=x["history"] + [h[:2] for h in job["history"]],
                owner=job["owner"],
            )
        if (
            x["source"] == "codex"
            and x["status"] == "RUNNING"
            and time.time() - x["updated"] > 300
        ):
            x["status"] = "STALE"
        cards.append(
            {
                "phase": x["source"],
                "kind": x["source"],
                "depends_on": [],
                "summary": "",
                "session": None,
                "tests": [],
                "changed": [],
                "artifacts": 0,
                "priority": 0,
                "iterations": 0,
                "model": "UNKNOWN",
                "inBytes": 0,
                "outBytes": 0,
                "mode": "",
                "execution_time": 0,
                "base_revision": "",
                "result_revision": None,
                "commit": None,
                "approval": None,
                "reviewed": None,
                "retry": None,
                "reason": None,
                **x,
                "version": row["version"],
                "project": row["project"],
            }
        )
    for x in workers:
        x.update(source="worker", parent_id=parents.get(x["task_id"]))
    for x in workers + cards:
        if x.get("parent_id") in links:
            # Keep the canonical planning id for optimistic edits.
            x["planning_parent"] = x["parent_id"]
            x["parent_id"] = links[x["parent_id"]]
    return workers + cards

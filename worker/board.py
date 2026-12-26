"""Non-executable planning data and observation projections in the orchestrator DB."""

import json
import re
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
    owner: Literal["unassigned", "kimi", "codex", "strata", "auto"] = "unassigned"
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


def prepare(e, a):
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
            e.db.execute("SELECT info FROM registry WHERE id=?", (pid,)).fetchone()[0]
        )
        require(fields.milestone in info["milestones"], "unknown milestone")
    if fields.owner == "strata":
        require(e.providers.strata_allowed(pid), "Strata not allowed")
    if fields.owner == "kimi":
        require(
            str(e.project(pid).root) == root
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
    return x


def persist(e, x):
    creating = not x.get("version")
    if creating:
        require(
            not e.db.execute(
                "SELECT 1 FROM cards WHERE id=?", (x["task_id"],)
            ).fetchone(),
            "duplicate card",
        )
    else:
        stored = lookup(e, x["task_id"])
        require(
            stored
            and stored["version"] == x["version"]
            and stored["project"] == x["project"],
            "stale card",
        )
    save(e, x)
    e.emit(
        "CARD_CREATED" if creating else "CARD_UPDATED",
        x,
        source="web",
        agent="board",
        payload={"status": x["status"]},
    )


def edit(e, a):
    with e.transaction():
        x = prepare(e, a)
        if x:
            persist(e, x)


def launch(e, a):
    # No backlog scan. One authenticated action queues exactly one reviewed draft.
    require(a.request_id and a.card and a.card.status == "READY", "launch fields")
    creating = a.version == 0
    key = "card-" + a.request_id if creating else a.id
    row = e.db.execute("SELECT * FROM cards WHERE id=?", (key,)).fetchone()
    if row and row["job_id"]:
        body = json.loads(row["body"])
        require(
            row["version"] == a.version + 1
            and body.get("launch_id") == a.request_id
            and (not creating or row["project"] == a.id)
            and all(body.get(k) == v for k, v in a.card.model_dump().items()),
            "stale launch",
        )
        return
    require(not creating or not row, "duplicate card")
    x = prepare(
        e, a.model_copy(update={"action": "card_create" if creating else "card_update"})
    )
    require(x and x["criteria"].strip(), "missing criteria")
    x["launch_id"] = a.request_id
    enqueue(e, x, draft=True)


def dispatch(e, a):
    x = lookup(e, a.id)
    require(x and x["version"] == a.version, "stale card")
    enqueue(e, x)


def enqueue(e, x, *, draft=False):
    require(
        x
        and x["source"] == "manual"
        and x["owner"] in ("kimi", "strata", "codex", "auto")
        and x["status"] == "READY"
        and x["criteria"].strip(),
        "not ready",
    )
    pid = x["project"]
    require(
        active(e, pid)
        == str(
            (e.read_project(pid) if x["owner"] == "strata" else e.project(pid)).root
        ),
        "project mismatch",
    )
    profile = profiles.stored(e, pid)[1]
    require(profile.lifecycle_stage not in ("PAUSED", "ARCHIVED"), "project paused")
    if x["owner"] == "strata":
        opts = e.options()
        state = e.providers.options("strata")
        require(
            not opts["paused"]
            and not opts["force_codex"]
            and state["enabled"]
            and not state["paused"]
            and not state["draining"],
            "Strata paused",
        )
        e.submit(
            Job(
                project=pid,
                task=x["title"],
                criteria=[x["criteria"]],
                kind="analyze",
                provider="strata",
                role="researcher",
                local_only=True,
                milestone=x.get("milestone"),
            ),
            card=x,
            draft=draft,
        )
        return
    provider = x["owner"]
    require(
        provider == "auto" or provider in e.project(pid).providers,
        "provider not permitted",
    )
    require(provider != "kimi" or profile.kimi_enabled, "delegation disabled")
    opts = e.options()
    require(
        not opts["paused"]
        and (
            provider != "kimi" or (not opts["pause_kimi"] and not opts["force_codex"])
        ),
        "not available",
    )
    e.submit(
        Job(
            project=pid,
            provider=provider,
            task=x["title"],
            criteria=[x["criteria"]],
            mode="SAFE",
            milestone=x.get("milestone"),
        ),
        card=x,
        draft=draft,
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


def progress(e, pid, key, title, stage, version):
    """One explicitly reported work item per project/key, never executable."""
    import hashlib

    stages = {
        "planning": "CREATED",
        "implementation": "IN_PROGRESS",
        "testing": "IN_PROGRESS",
        "review": "REVIEW_PENDING",
        "blocked": "BLOCKED",
        "done": "COMPLETED",
        "cancelled": "CANCELLED",
    }
    require(
        re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", key)
        and public(key) == key
        and (stage in stages or stage == "status"),
        "invalid progress",
    )
    with e.transaction():
        root = active(e, pid)
        ident = (
            "progress-" + hashlib.sha256((root + "/" + key).encode()).hexdigest()[:32]
        )
        prev = lookup(e, ident)
        if stage == "status":
            if not prev:
                return {"id": ident, "stage": "unknown", "version": 0}
            require(
                prev["project"] == pid and prev["source"] == "progress",
                "not a chat report",
            )
            return {
                "id": ident,
                "stage": prev["phase"],
                "version": prev["version"],
                "title": prev["title"],
            }
        require(
            0 < len(title.strip()) <= 150
            and title.isprintable()
            and public(title) == title,
            "unsafe title",
        )
        now = time.time()
        if prev:
            require(
                prev["project"] == pid and prev["source"] == "progress",
                "not a chat report",
            )
            if prev["phase"] == stage and prev["title"] == title:
                return {"id": ident, "stage": stage, "version": prev["version"]}
        require(version == (prev["version"] if prev else 0), "stale report")
        row = prev or {
            "task_id": ident,
            "source": "progress",
            "owner": "codex",
            "project": pid,
            "created": now,
            "history": [],
        }
        # A suggested key is a correlation reference only, never an identity
        # credential. Match the exact observed turn inside the same project.
        if not prev and re.fullmatch(r"chat-[0-9a-f]{12}", key):
            origin = lookup(e, "turn-" + key[5:])
            require(
                origin and origin["source"] == "codex" and origin["project"] == pid,
                "unmatched chat turn",
            )
            row["session"] = origin["session"]
        row.update(
            progress_key=key,
            phase=stage,
            title=title,
            updated=now,
            status=stages[stage],
            summary=stage,
            kind="progress",
        )
        row["history"] = (row["history"] + [[now, stages[stage]]])[-80:]
        row["reports"] = (row.get("reports", []) + [[now, stage]])[-80:]
        save(e, row)
        e.emit(
            "CARD_UPDATED" if prev else "CARD_CREATED",
            row,
            source="codex",
            agent="codex-mcp",
            payload={"stage": stage, "status": row["status"]},
        )
    return {"id": ident, "stage": stage, "version": version + 1}


def report_hint(e, pid, turn):
    """Only correlation IDs and observed phases, never model or repository text."""
    from . import registry

    if (
        e.archived(pid)
        or not registry.permit(e, pid)
        or not e.providers.data_allowed({"project": pid}, "codex", client=True)
    ):
        return None
    hint = {"new": "chat-" + turn["task_id"].removeprefix("turn-")}
    last = e.db.execute(
        """
        SELECT json_extract(body,'$.progress_key'),json_extract(body,'$.phase'),version
        FROM cards WHERE project=? AND id GLOB 'progress-*' AND job_id IS NULL
          AND json_extract(body,'$.session')=?
          AND json_extract(body,'$.source')='progress'
        ORDER BY json_extract(body,'$.updated') DESC LIMIT 1
        """,
        (pid, turn["session"]),
    ).fetchone()
    if last and last[1] not in ("done", "cancelled"):
        hint.update(previous=last[0], phase=last[1], version=last[2])
    return hint

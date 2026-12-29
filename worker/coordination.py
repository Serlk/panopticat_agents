"""Private project mailboxes for separate local Codex processes.

Neither model input nor telemetry identifiers are sender credentials. Only the
daemon sets peer for a verified STDIO child. No authority to modify a task.
"""

import contextvars
import os
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import atlas, codex_proc, handoffs, memory, registry, trees
from .policy import Strict, require

peer = contextvars.ContextVar("coordination_peer", default=None)
TTL = 7200
KINDS = ("dependency", "blocked", "interface", "ready")
SCHEMA = (
    handoffs.SCHEMA
    + """
CREATE TABLE IF NOT EXISTS coord_members(
 host TEXT, sid TEXT, project TEXT, turn TEXT, seen REAL, active INTEGER, scope TEXT NOT NULL, PRIMARY KEY(host,sid));
CREATE TABLE IF NOT EXISTS coord_mail(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, scope TEXT, revision TEXT,
 sender TEXT, recipient TEXT, origin TEXT, topic INTEGER, request TEXT, fingerprint TEXT,
 category TEXT, body TEXT, created REAL, expires REAL, delivered REAL, ack REAL,
 UNIQUE(sender,request));
CREATE INDEX IF NOT EXISTS coord_inbox ON coord_mail(project,recipient,seq);
CREATE INDEX IF NOT EXISTS coord_job ON coord_mail(origin) WHERE delivered IS NULL;
CREATE INDEX IF NOT EXISTS coord_expiry ON coord_mail(expires);
"""
)


class Request(Strict):
    action: Literal["peers", "send", "read", "ack", "sent", "signal", "propose"]
    target: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,48}$")
    recipient: str | None = Field(default=None, pattern=r"^[0-9a-f]{24}$")
    kind: Literal["dependency", "blocked", "interface", "ready"] | None = None
    note: str | None = Field(default=None, min_length=1, max_length=360)
    revision: str | None = Field(
        default=None, pattern=r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$"
    )
    key: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{8,64}$")
    reply_to: int | None = Field(default=None, gt=0, lt=2**63)
    after: int = Field(default=0, ge=0, lt=2**63)
    ids: list[int] = Field(default_factory=list, max_length=16)
    job: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


def origin(pid, hook=False):
    """Linux same-user boundary. Verify both launcher and native client."""
    try:
        proc = Path("/proc") / str(pid)
        collector = codex_proc.Collector()
        child = collector._stat(pid)
        if not child or not child.live or not collector._same(child):
            return None
        root = Path(__file__).resolve().parents[1]
        script = root / ("observe.py" if hook else "entry.py")
        python = Path("/usr/bin/python3") if hook else root / ".venv/bin/python"
        if not (proc / "exe").samefile(python):
            return None
        # Compare only the expected invocation, never an environment block.
        with (proc / "cmdline").open("rb") as stream:
            argv = stream.read(1024).split(b"\0")
        if argv[1:] not in (
            [b"-I", os.fsencode(script), b""],
            [b"-I", b"-B", os.fsencode(script), b""],
        ):
            return None
        parent = collector._stat(child.ppid)
        if not parent:
            return None
        binary = Path("/proc") / str(parent.pid) / "exe"
        if hook and binary.readlink().name in ("sh", "bash", "dash", "zsh"):
            parent = collector._stat(parent.ppid)
            if not parent:
                return None
            binary = Path("/proc") / str(parent.pid) / "exe"
        targets = (
            Path.home() / ".local/share/codex-engineering/current/bin/codex",
            Path.home() / ".local/bin/codex",
            Path("/usr/bin/codex"),
        )
        if not any(path.is_file() and binary.samefile(path) for path in targets):
            return None
        key = collector.ancestor(pid)
        if key and key == collector.ancestor(parent.pid) and collector._same(child):
            return key
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def address(host, sid, pid):
    return trees.digest([host, sid, pid])[:24]


def bind(e, host, pid, sid, turn, event):
    """Update presence only from verified hooks, independently of telemetry dedupe."""
    if not host or not sid:
        return None
    if event == "SessionEnd":
        e.db.execute("DELETE FROM coord_members WHERE host=? AND sid=?", (host, sid))
        return None
    if event in ("Interrupt", "Stop"):
        e.db.execute(
            "UPDATE coord_members SET active=0 WHERE host=? AND sid=? AND project=? AND (turn=? OR ? IS NULL)",
            (host, sid, pid, turn, turn),
        )
        return None
    if event != "UserPromptSubmit" or not turn:
        return None
    try:
        scope, _ = access(e, pid)
    except atlas.ERRORS:
        e.db.execute("DELETE FROM coord_members WHERE host=? AND sid=?", (host, sid))
        return None
    now = time.time()
    with e.transaction():
        e.db.execute("DELETE FROM coord_members WHERE seen<?", (now - TTL,))
        e.db.execute("DELETE FROM coord_mail WHERE expires<=?", (now,))
        e.db.execute("DELETE FROM coord_drafts WHERE expires<=?", (now,))
        e.db.execute(
            """INSERT INTO coord_members VALUES(?,?,?,?,?,1,?)
          ON CONFLICT(host,sid) DO UPDATE SET project=excluded.project,turn=excluded.turn,seen=excluded.seen,active=1,scope=excluded.scope
          WHERE coord_members.turn != excluded.turn""",
            (host, sid, pid, turn, now, scope),
        )
    return pending(e, pid, host)


def member(e, pid, host):
    row = e.db.execute(
        """SELECT m.* FROM coord_members m WHERE m.host=? AND m.project=? AND m.seen>? AND m.active=1
        AND NOT EXISTS(SELECT 1 FROM coord_members x WHERE x.host=m.host AND x.sid!=m.sid)""",
        (host, pid, time.time() - TTL),
    ).fetchone()
    if not row:
        return None
    try:
        if access(e, pid)[0] != row["scope"]:
            return None
    except atlas.ERRORS:
        return None
    return address(host, row["sid"], pid), row["turn"]


def pending(e, pid, host):
    active = member(e, pid, host)
    if not active:
        return None
    refs = e.db.execute(
        """SELECT scope,revision FROM coord_mail WHERE project=? AND recipient=?
            AND ack IS NULL AND expires>?""",
        (pid, active[0], time.time()),
    ).fetchall()
    if not refs:
        return 0
    try:
        scope, git = access(e, pid)
        revision = memory.head(git)
    except atlas.ERRORS:
        return None
    return sum(tuple(r) == (scope, revision) for r in refs)


def access(e, pid):
    pin, _, git, _ = memory.scope(e, pid, False)
    require(
        e.providers.data_allowed({"project": pid}, "codex", client=True),
        "coordination denied",
    )
    return trees.digest([pid, atlas.fingerprint(pin)]), git


def emit(e, pid, origin, kind, category):
    e.emit(
        kind,
        {"task_id": origin, "project": pid},
        source="coordination",
        agent="project",
        payload={"category": category},
    )


def send(e, pid, scope, rev, me, turn, q, now):
    require(q.key and q.kind and q.revision == rev, "revision and request key required")
    if q.action == "signal":
        require(
            q.job and not (q.note or q.recipient or q.reply_to),
            "structured signal only",
        )
        target = worker_attempt(e, pid, e.get(q.job), me, rev)
        origin_id = q.job
    else:
        require(
            not q.job
            and q.recipient
            and q.recipient != me
            and q.note
            and memory.safe(q.note)
            and not re.search(
                r"://|[<>]|(?:^|\s)(?:/|~|\.\./)|[A-Za-z0-9_=-]{64,}", q.note
            ),
            "unsafe or incomplete message",
        )
        target = q.recipient
        origin_id = turn
    request_key = trees.digest(q.key)
    # Preserve retries of pre-handoff send and signal requests across upgrades.
    fingerprint = trees.digest([scope, target, q.model_dump(exclude={"target"})])
    prior = e.db.execute(
        "SELECT seq,fingerprint FROM coord_mail WHERE sender=? AND request=?",
        (me, request_key),
    ).fetchone()
    if prior:
        require(prior[1] == fingerprint, "request id conflict")
        return {"seq": prior[0], "duplicate": True}
    if q.action == "send":
        require(
            any(
                address(r["host"], r["sid"], pid) == target
                for r in peers(e, pid, now, scope)
            ),
            "recipient unavailable",
        )
    topic = None
    if q.reply_to:
        parent = e.db.execute(
            """SELECT topic,seq FROM coord_mail WHERE project=? AND scope=? AND revision=?
            AND recipient=? AND sender=? AND seq=? AND delivered IS NOT NULL AND expires>?""",
            (pid, scope, rev, me, target, q.reply_to, now),
        ).fetchone()
        require(parent, "invalid reply")
        topic = parent[0] or parent[1]
    require(
        e.db.execute(
            "SELECT count(*) FROM coord_mail WHERE project=?", (pid,)
        ).fetchone()[0]
        < 512
        and e.db.execute(
            "SELECT count(*) FROM coord_mail WHERE sender=? AND created>?",
            (me, now - 60),
        ).fetchone()[0]
        < 16,
        "mailbox busy",
    )
    seq = e.db.execute(
        """INSERT INTO coord_mail(project,scope,revision,sender,recipient,origin,topic,request,fingerprint,
        category,body,created,expires) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            pid,
            scope,
            rev,
            me,
            target,
            origin_id,
            topic,
            request_key,
            fingerprint,
            q.kind,
            q.note,
            now,
            now + TTL,
        ),
    ).lastrowid
    emit(e, pid, origin_id, "COORDINATION_SENT", q.kind)
    return {"seq": seq, "thread": topic or seq, "duplicate": False}


def peers(e, pid, now, scope):
    return e.db.execute(
        """SELECT m.* FROM coord_members m WHERE m.project=? AND m.scope=? AND m.seen>?
        AND NOT EXISTS(SELECT 1 FROM coord_members x WHERE x.host=m.host AND x.sid!=m.sid)
        ORDER BY m.seen DESC LIMIT 64""",
        (pid, scope, now - TTL),
    ).fetchall()


def mailbox(e, pid, scope, rev, me, turn, q, now):
    if q.action == "propose":
        return handoffs.propose(e, pid, scope, rev, me, turn, q, now)
    require(q.target is None, "cross-project proposal required")
    if q.action == "peers":
        return {
            "self": me,
            "turn": turn,
            "revision": rev,
            "peers": [
                {
                    "recipient": address(r["host"], r["sid"], pid),
                    "turn": r["turn"],
                    "seen": r["seen"],
                    "active_turn": bool(r["active"]),
                }
                for r in peers(e, pid, now, scope)
                if address(r["host"], r["sid"], pid) != me
            ],
        }
    if q.action in ("send", "signal"):
        return send(e, pid, scope, rev, me, turn, q, now)
    if q.action == "ack":
        require(q.ids and all(0 < i < 2**63 for i in q.ids), "message ids required")
        for i in set(q.ids):
            row = e.db.execute(
                """SELECT ack,category FROM coord_mail WHERE project=? AND scope=? AND revision=?
                    AND recipient=? AND seq=? AND delivered IS NOT NULL AND expires>?""",
                (pid, scope, rev, me, i, now),
            ).fetchone()
            require(row, "message unavailable")
            if not row[0]:
                e.db.execute("UPDATE coord_mail SET ack=? WHERE seq=?", (now, i))
                emit(e, pid, turn, "COORDINATION_ACK", row[1])
        return {"acknowledged": sorted(set(q.ids))}
    incoming = q.action == "read"
    where = "recipient=? AND ack IS NULL" if incoming else "sender=?"
    rows = e.db.execute(
        f"""SELECT * FROM coord_mail WHERE project=? AND scope=? AND {where}
        AND seq>? AND expires>? ORDER BY seq LIMIT 17""",
        (pid, scope, me, q.after, now),
    ).fetchall()
    items = []
    for r in rows[:16]:
        item = {
            k: r[k]
            for k in (
                "seq",
                "origin",
                "category",
                "created",
                "expires",
                "delivered",
                "ack",
            )
        }
        item.update(
            thread=r["topic"] or r["seq"],
            stale=r["revision"] != rev,
            peer=r["sender" if incoming else "recipient"],
        )
        if not incoming and r["body"] is None:
            item["offered"] = item.pop("delivered")
        if incoming and r["request"].startswith("forward-"):
            source = e.db.execute(
                "SELECT project,revision FROM coord_drafts WHERE seq=? AND state='SENT' AND target=? AND expires>?",
                (r["seq"], pid, now),
            ).fetchone()
            if not source:
                item["stale"] = True
            else:
                item["from_project"], item["source_revision"] = source
        if incoming and not item["stale"]:
            if not r["delivered"]:
                e.db.execute(
                    "UPDATE coord_mail SET delivered=? WHERE seq=?", (now, r["seq"])
                )
                item["delivered"] = now
            item["untrusted_note"] = r["body"]
        items.append(item)
    return {
        **(
            {"handoffs": handoffs.outbox(e, pid, scope, me, now)}
            if not incoming
            else {}
        ),
        "items": items,
        "after": items[-1]["seq"] if items else q.after,
        "more": len(rows) > 16,
        "revision": rev,
    }


async def dispatch(e, q):
    pid = registry.current(e)
    host = peer.get()
    require(pid and host, "verified primary chat required")
    active = member(e, pid, host)
    require(active, "missing or ambiguous primary chat")
    scope, git = access(e, pid)
    rev = await memory.bounded_read(memory.head, git)
    require(rev == await memory.bounded_read(memory.head, git), "revision changed")
    with e.transaction():
        require(
            member(e, pid, host) == active and access(e, pid)[0] == scope,
            "chat changed",
        )
        now = time.time()
        e.db.execute("DELETE FROM coord_mail WHERE expires<=?", (now,))
        e.db.execute("DELETE FROM coord_drafts WHERE expires<=?", (now,))
        return mailbox(e, pid, scope, rev, *active, q, now)


def worker_attempt(e, pid, t, me, rev):
    from . import routing

    require(
        t["project"] == pid
        and t.get("coord_owner") == me
        and t["status"] == "RUNNING"
        and t.get("base_revision") == rev
        and t.get("kind") == "task"
        and t.get("phase") == "task"
        and t.get("owner") in ("kimi", "codex")
        and not t.get("static_read")
        and not t.get("script_name")
        and not t.get("advisory")
        and not t.get("read_contract")
        and t.get("attempts")
        and t["attempts"][-1]["provider"] == t["owner"]
        and not routing.changed(e, t)
        and e.providers.data_allowed(t, t["owner"]),
        "worker unavailable",
    )
    return trees.digest(
        [t["task_id"], len(t["attempts"]), t["attempts"][-1]["at"], t["owner"], me]
    )


async def notices(e, t):
    """Only fixed enums cross the existing authorized workspace reply."""
    me = t.get("coord_owner")
    if not me:
        return []
    try:
        pid = t["project"]
        if not e.db.execute(
            "SELECT 1 FROM coord_mail WHERE origin=? AND delivered IS NULL AND expires>? LIMIT 1",
            (t["task_id"], time.time()),
        ).fetchone():
            return []
        scope, git = access(e, pid)
        if await memory.bounded_read(memory.head, git) != t["base_revision"]:
            return []
        with e.transaction():
            current = e.get(t["task_id"])
            target = worker_attempt(e, pid, t, me, t["base_revision"])
            if (
                target != worker_attempt(e, pid, current, me, t["base_revision"])
                or scope != access(e, pid)[0]
            ):
                return []
            rows = e.db.execute(
                """SELECT seq,category FROM coord_mail WHERE project=? AND scope=? AND revision=?
                    AND recipient=? AND delivered IS NULL AND expires>? ORDER BY seq LIMIT 8""",
                (pid, scope, t["base_revision"], target, time.time()),
            ).fetchall()
            for row in rows:
                e.db.execute(
                    "UPDATE coord_mail SET delivered=? WHERE seq=?",
                    (time.time(), row[0]),
                )
            return [r[1] for r in rows if r[1] in KINDS]
    except atlas.ERRORS:
        return []

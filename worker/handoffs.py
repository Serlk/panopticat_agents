"""One owner decision per cross-project note. No prompt or model can grant consent."""

import re
import time
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import atlas, memory, trees
from .policy import Strict, require
from .store import bounded_writer

SCHEMA = """
CREATE TABLE IF NOT EXISTS coord_drafts(
 id TEXT PRIMARY KEY, project TEXT NOT NULL, scope TEXT NOT NULL, revision TEXT NOT NULL,
 sender TEXT NOT NULL, origin TEXT NOT NULL, request TEXT NOT NULL, target TEXT NOT NULL,
 category TEXT NOT NULL, note TEXT NOT NULL, expires REAL NOT NULL, state TEXT NOT NULL,
 decision TEXT, seq INTEGER UNIQUE, UNIQUE(sender, request));
CREATE INDEX IF NOT EXISTS coord_drafts_expiry ON coord_drafts(expires);
"""


class Choice(Strict):
    id: str = Field(pattern="^[0-9a-f]{64}$")
    action: Literal["send", "reject"]
    destination: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


def propose(e, pid, scope, rev, me, turn, q, now):
    from . import coordination as co

    require(
        q.target
        and q.target != pid
        and q.revision == rev
        and q.key
        and q.kind
        and not (q.job or q.recipient or q.reply_to or q.ids or q.after)
        and q.note
        and memory.safe(q.note)
        and not re.search(
            r"://|[<>@\x60]|(?:^|\s)(?:/|~|\.\./)|[A-Za-z0-9_=-]{64,}", q.note
        ),
        "invalid handoff",
    )
    # Do not resolve a foreign project or reveal whether its client is active to the sender.
    key = trees.digest(q.key)
    ident = trees.digest([pid, scope, me, turn, q.model_dump()])
    prior = e.db.execute(
        "SELECT id,state FROM coord_drafts WHERE sender=? AND request=?", (me, key)
    ).fetchone()
    if prior:
        require(prior[0] == ident, "request id conflict")
        return {"draft": ident, "state": prior[1]}
    require(
        e.db.execute(
            "SELECT COUNT(*) FROM coord_drafts WHERE state='PENDING' AND expires>?",
            (now,),
        ).fetchone()[0]
        < 32
        and e.db.execute(
            "SELECT COUNT(*) FROM coord_drafts WHERE sender=? AND expires>?", (me, now)
        ).fetchone()[0]
        < 8,
        "too many drafts",
    )
    e.db.execute(
        """INSERT INTO coord_drafts
    (id,project,scope,revision,sender,origin,request,target,category,note,expires,state)
    VALUES(?,?,?,?,?,?,?,?,?,?,?,'PENDING')""",
        (ident, pid, scope, rev, me, turn, key, q.target, q.kind, q.note, now + co.TTL),
    )
    co.emit(e, pid, turn, "COORDINATION_PROPOSED", q.kind)
    return {"draft": ident, "state": "PENDING"}


def outbox(e, pid, scope, me, now):
    return [
        dict(row)
        for row in e.db.execute(
            """SELECT d.id,d.target,d.state,d.seq,m.delivered,m.ack
        FROM coord_drafts d LEFT JOIN coord_mail m ON m.seq=d.seq
        WHERE d.project=? AND d.scope=? AND d.sender=? AND d.expires>? ORDER BY d.rowid DESC LIMIT 8""",
            (pid, scope, me, now),
        )
    ]


def counts(e):
    return dict(
        e.db.execute(
            """SELECT project,count(*) FROM coord_drafts
        WHERE state='PENDING' AND expires>? GROUP BY project""",
            (time.time(),),
        )
    )


def resolve(e, row):
    """Only invoked by the control plane, never from project MCP."""
    from . import coordination as co

    source, git = co.access(e, row["project"])
    require(source == row["scope"], "source changed")
    target, other = co.access(e, row["target"])
    return source, git, target, other


def recipients(e, row, scope, revision, now):
    from . import coordination as co

    target = row["target"]
    for peer in co.peers(e, target, now, scope):
        address = co.address(peer["host"], peer["sid"], target)
        stamp = trees.digest([row["id"], scope, revision, address, peer["turn"]])
        yield (
            address,
            {"turn": peer["turn"], "destination": stamp, "revision": revision},
        )


async def snapshot(e, row):
    source, git, target, other = resolve(e, row)
    require(
        await memory.bounded_read(memory.head, git) == row["revision"], "source changed"
    )
    return source, target, await memory.bounded_read(memory.head, other)


async def pending(e, check):
    now = time.time()
    candidates = []
    for row in e.db.execute(
        "SELECT * FROM coord_drafts WHERE state='PENDING' AND expires>? ORDER BY rowid LIMIT 32",
        (now,),
    ).fetchall():
        try:
            candidates.append((row, await snapshot(e, row)))
        except atlas.ERRORS:
            candidates.append((row, None))
        check()
    # Do not keep disclosed text across an await. Another operator may have
    # consumed the draft, or an earlier project's grant may have changed.
    check()
    now = time.time()
    result = []
    for row, observed in candidates:
        if not e.db.execute(
            "SELECT 1 FROM coord_drafts WHERE id=? AND state='PENDING' AND expires>?",
            (row["id"], now),
        ).fetchone():
            continue
        data = {
            k: row[k]
            for k in (
                "id",
                "project",
                "target",
                "revision",
                "category",
                "expires",
                "origin",
            )
        }
        data["recipients"] = []
        try:
            if observed is not None and resolve(e, row)[2] == observed[1]:
                data["recipients"] = [
                    view
                    for _, view in recipients(e, row, observed[1], observed[2], now)
                ]
                data["note"] = row["note"]
        except atlas.ERRORS:
            pass
        result.append(data)
    return result


async def decide(e, choice, check):
    from . import coordination as co

    check()

    def current():
        row = e.db.execute(
            "SELECT * FROM coord_drafts WHERE id=? AND expires>?",
            (choice.id, time.time()),
        ).fetchone()
        require(row, "draft expired")
        return row

    send = choice.action == "send"
    require(send == bool(choice.destination), "invalid decision")
    row = current()
    old = await snapshot(e, row) if send and row["state"] == "PENDING" else None

    async def preflight():
        check()
        if old is not None and current()["state"] == "PENDING":
            require(old == await snapshot(e, row), "revision changed")

    decision = trees.digest(choice.model_dump())
    async with bounded_writer(e, preflight=preflight):
        check()
        row = current()
        if row["state"] != "PENDING":
            require(row["decision"] == decision, "already decided")
            return {"seq": row["seq"], "state": row["state"]}
        seq = None
        if send:
            require(old is not None, "draft changed")
            now = time.time()
            source, _, scope, _ = resolve(e, row)
            require((source, scope) == old[:2], "scope changed")
            address = next(
                (
                    k
                    for k, v in recipients(e, row, scope, old[2], now)
                    if v["destination"] == choice.destination
                ),
                None,
            )
            require(address, "recipient changed")
            require(
                e.db.execute(
                    "SELECT COUNT(*) FROM coord_mail WHERE project=? AND expires>?",
                    (row["target"], now),
                ).fetchone()[0]
                < 512,
                "mailbox full",
            )
            seq = e.db.execute(
                """INSERT INTO coord_mail(project,scope,revision,sender,recipient,origin,request,fingerprint,
               category,body,created,expires) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    row["target"],
                    scope,
                    old[2],
                    row["sender"],
                    address,
                    row["origin"],
                    "forward-" + row["id"],
                    decision,
                    row["category"],
                    row["note"],
                    now,
                    row["expires"],
                ),
            ).lastrowid
            co.emit(e, row["target"], None, "COORDINATION_RECEIVED", row["category"])
        state = "SENT" if send else "REJECTED"
        e.db.execute(
            "UPDATE coord_drafts SET state=?,decision=?,seq=?,note='' WHERE id=?",
            (state, decision, seq, row["id"]),
        )
        co.emit(
            e, row["project"], row["origin"], "COORDINATION_" + state, row["category"]
        )
        return {"seq": seq, "state": state}


def mount(app, e, auth, config):
    @app.get("/api/coordination/drafts")
    async def drafts(r: Request):
        def check():
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            config()

        check()
        return {"drafts": await pending(e, check)}

    @app.post("/api/coordination/decision")
    async def decision(r: Request, choice: Choice):
        def check():
            auth.check(r, True)
            config()

        try:
            return await decide(e, choice, check)
        except atlas.ERRORS:
            raise HTTPException(409, "draft or scope changed") from None

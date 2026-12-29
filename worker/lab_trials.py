"""Atomic registration primitives shared by the prospective Lab pilots."""

import json

from . import lab_registry as reg
from .policy import require


def claim(e, ns, tags, owner, *, exclusive=False):
    require(e.db.in_transaction, "transaction required")
    taken = e.db.execute(
        """SELECT DISTINCT trial FROM lab_holdouts
      WHERE scope=? AND tag IN (SELECT value FROM json_each(?))""",
        (ns, json.dumps(tags)),
    )
    # A backup can predate the plan yet carry its reservations after restore.
    # Only idempotent development exposure may reuse the same owner.
    require(
        all(not exclusive and row[0] == owner for row in taken),
        "holdout already exposed",
    )
    e.db.executemany(
        "INSERT OR IGNORE INTO lab_holdouts VALUES(?,?,?)",
        ((ns, tag, owner) for tag in tags),
    )


def load(e, ns, key, kind, protocol, limit, *, body_limit=None):
    row = e.db.execute(
        """SELECT CASE WHEN length(CAST(digest AS blob))=64 THEN CAST(digest AS blob) END,
        CASE WHEN ? IS NULL OR length(CAST(body AS blob))<=? THEN CAST(body AS blob) END
        FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=1""",
        (body_limit, body_limit, ns, kind, key),
    ).fetchone()
    if not row:
        return None, None
    require(row[0] and row[1], "invalid trial data")
    digest, body = row[0].decode("ascii"), row[1].decode("utf-8")
    raw = reg.regular(reg.path_for(e.root, ns, digest, create=False), limit)
    plan = json.loads(raw, object_pairs_hook=reg.unique)
    obj = json.loads(body, object_pairs_hook=reg.unique)
    require(
        reg.sha(raw) == digest == obj["digest"]
        and reg.encode(plan) == raw
        and plan["id"] == key == obj["id"]
        and plan["scope"] == ns
        and plan["protocol"] == protocol
        and obj["version"] == 1
        and obj["status"]
        in ("READY", "STARTED", "RECORDED", "INTERRUPTED", "HISTORICAL")
        and (
            obj["status"] == "HISTORICAL"
            or ("result" in obj) == (obj["status"] == "RECORDED")
        ),
        "invalid trial plan",
    )
    return plan, obj


def transition(e, pid, ns, kind, obj, state, result=None):
    require(
        e.db.in_transaction
        and reg.scope(e, pid) == ns
        and (obj["status"], state)
        in {("READY", "STARTED"), ("STARTED", "INTERRUPTED"), ("STARTED", "RECORDED")}
        and (result is not None) == (state == "RECORDED"),
        "invalid transition",
    )
    new = obj | {"status": state}
    if result:
        new["result"] = result
    require(
        e.db.execute(
            """UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=1
       AND digest=? AND body=?""",
            (
                reg.encode(new).decode(),
                ns,
                kind,
                obj["id"],
                obj["digest"],
                reg.encode(obj).decode(),
            ),
        ).rowcount
        == 1,
        "trial changed",
    )
    reg.event(e, pid, ns, kind, new)
    return new

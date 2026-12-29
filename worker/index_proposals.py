"""Owner-linked Atlas experiments. These observations confer no switch rights."""

import json
import time
import uuid

from . import atlas, memory
from . import embedding_profiles as ep
from .policy import require

PROTOCOL = "atlas-gaps-v2"
SCHEMA = """
CREATE TABLE IF NOT EXISTS atlas_proposals(
 seq INTEGER PRIMARY KEY,project TEXT NOT NULL,pin TEXT NOT NULL,
 id TEXT NOT NULL UNIQUE,body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS atlas_proposal_scope ON atlas_proposals(project,pin,seq);
"""
NEXT = {
    "OBSERVED": {"PROPOSED"},
    "PROPOSED": {"EXPERIMENT_PENDING", "REJECTED"},
    "EXPERIMENT_PENDING": {"EXPERIMENT_RUNNING", "REJECTED"},
    "EXPERIMENT_RUNNING": {"VALIDATED", "REJECTED"},
    "VALIDATED": {"APPROVED", "REJECTED"},
    "APPROVED": {"APPLIED"},
    "APPLIED": {"ROLLED_BACK"},
}


def coverage(db, pid):
    """Ordinary background work replaces NULLs with embeddings or skipped markers."""
    return tuple(
        db.execute(
            """SELECT count(*), count(*) FILTER(WHERE length(vector)=1024), count(vector)
                 FROM rag_units WHERE project=?""",
            (pid,),
        ).fetchone()
    )


def get(db, pid, ident):
    row = db.execute(
        "SELECT body FROM atlas_proposals WHERE project=? AND id=?", (pid, ident)
    ).fetchone()
    return json.loads(row[0]) if row else None


def move(e, pid, item, stage, reason, **details):
    require(stage in NEXT.get(item["stage"], set()), "invalid proposal transition")
    item.update(stage=stage, **details)
    item["history"].append({"stage": stage, "at": time.time(), "reason": reason})
    e.db.execute(
        """INSERT INTO atlas_proposals(project,pin,id,body) VALUES(?,?,?,?)
              ON CONFLICT(id) DO UPDATE SET body=excluded.body""",
        (pid, item["pin"], item["id"], json.dumps(item, allow_nan=False)),
    )
    if stage == "PROPOSED":
        e.db.execute(
            """DELETE FROM atlas_proposals WHERE project=? AND seq NOT IN
                    (SELECT seq FROM atlas_proposals WHERE project=? ORDER BY seq DESC LIMIT 20)""",
            (pid, pid),
        )
    e.emit(
        "LAB_OPTIMIZATION_" + stage,
        project=pid,
        source="lab",
        payload={"protocol": PROTOCOL, "stage": stage, "reason": reason},
    )


def snapshot(e, pid, pin, rev):
    from . import index_versions as iv

    atlas.check_policy(e)
    if not ep.compatible(e) or not atlas.fresh(e, pid, pin, rev):
        return None
    stamp = atlas.fingerprint(pin)
    epoch, active = iv.alias(e.db, pid)
    t = iv.trial(e.db, pid)
    total, encoded, processed = coverage(e.db, pid)
    space = iv.space()
    rows = []
    draft = None
    for (body,) in e.db.execute(
        """SELECT body FROM atlas_proposals WHERE project=? AND pin=?
                                ORDER BY seq DESC LIMIT 20""",
        (pid, stamp),
    ):
        item = json.loads(body)
        phase = item["stage"]
        current = (
            item["revision"] == rev
            and item["space"] == space
            and not item.get("archived")
        )
        if phase in ("PROPOSED", "EXPERIMENT_PENDING"):
            current = (
                current
                and not t
                and item["epoch"] == epoch
                and item["parent"] == active
            )
            if current:
                draft = item["id"]
        elif phase in ("EXPERIMENT_RUNNING", "VALIDATED"):
            current = bool(
                current
                and t
                and t["id"] == item["id"]
                and item["epoch"] + 1 == epoch
                and (phase != "VALIDATED" or item["receipt"] == t["receipt"])
            )
        elif phase == "APPLIED":
            current = current and item["id"] == active
        rows.append(
            {
                k: v
                for k, v in item.items()
                if k
                in {
                    "id",
                    "stage",
                    "revision",
                    "missing",
                    "total",
                    "initial_vectors",
                    "cases",
                    "history",
                    "receipt",
                    "evaluation",
                }
            }
            | {
                "historical": not current,
                "requires_restart": (
                    phase in ("EXPERIMENT_PENDING", "EXPERIMENT_RUNNING", "VALIDATED")
                    and item.get("protocol") != PROTOCOL
                )
                or (
                    phase == "EXPERIMENT_PENDING"
                    and item.get("planned_coverage") != [total, encoded, processed]
                ),
            }
        )
    pending = e.db.execute(
        "SELECT 1 FROM rag_files WHERE project=? AND state='pending' LIMIT 1", (pid,)
    ).fetchone()
    eligible = not (t or pending or draft) and encoded < total <= iv.MAX_UNITS
    token = (
        ep.digest(
            [
                PROTOCOL,
                pid,
                stamp,
                rev,
                space,
                epoch,
                active,
                total,
                encoded,
                rows[0]["id"] if rows else None,
            ]
        )
        if eligible
        else None
    )
    return {
        "protocol": PROTOCOL,
        "missing": total - encoded,
        "total": total,
        "revision": rev,
        "token": token,
        "draft": draft,
        "items": rows,
    }


def observation(e, pid):
    """Last indexed revision only. Reporting must not run a model or refresh Git."""
    try:
        row = e.db.execute(
            "SELECT revision FROM rag_projects WHERE project=?", (pid,)
        ).fetchone()
        if row:
            atlas.check_policy(e)
            pin = memory.scope(e, pid, False)[0]
            view = snapshot(e, pid, pin, row[0])
            if view:
                return {k: v for k, v in view.items() if k not in {"token", "draft"}}
    except atlas.ERRORS:
        pass
    return None


def cases_digest(pid, ident, cases):
    return ep.digest([pid, ident, sorted((c.query, c.path) for c in cases)])


def edit(e, pid, pin, rev, op, baseline):
    from . import index_versions as iv

    stamp = iv.binding(e, pid, pin, rev)
    epoch, parent = iv.alias(e.db, pid)
    view = snapshot(e, pid, pin, rev)
    require(
        op.epoch == epoch and view and op.id is None and op.receipt is None,
        "stale observation",
    )
    if op.action == "propose":
        require(view["token"] and op.proposal == view["token"], "changed observation")
        item = {
            "protocol": PROTOCOL,
            "pin": stamp,
            "id": uuid.uuid4().hex,
            "revision": rev,
            "space": iv.space(),
            "epoch": epoch,
            "parent": parent,
            "stage": "OBSERVED",
            "missing": view["missing"],
            "total": view["total"],
            "history": [
                {"stage": "OBSERVED", "at": time.time(), "reason": "VECTOR_GAPS"}
            ],
        }
        move(e, pid, item, "PROPOSED", "EXTEND")
        return
    require(op.proposal and op.proposal == view["draft"], "stale proposal")
    item = get(e.db, pid, op.proposal)
    if op.action == "reject":
        move(e, pid, item, "REJECTED", "OWNER")
        return
    require(
        op.action == "plan" and baseline and view["missing"] > 0, "no missing vectors"
    )
    require(coverage(e.db, pid) == baseline[2], "baseline advanced")
    iv.validate_cases(e, pid, op.cases, planning=True)
    move(
        e,
        pid,
        item,
        "EXPERIMENT_PENDING",
        "FIXED_CASES",
        protocol=PROTOCOL,
        planned_baseline=baseline[0],
        planned_layout=baseline[1],
        planned_coverage=baseline[2],
        cases=len(op.cases),
        case_digest=cases_digest(pid, item["id"], op.cases),
    )


def start(e, pid, t, epoch, encoded, layout):
    item = get(e.db, pid, t["id"])
    require(
        item
        and item["pin"] == t["pin"]
        and item["revision"] == t["revision"]
        and item["space"] == t["space"]
        and item["parent"] == t["parent"]
        and item["epoch"] == epoch
        and item.get("protocol") == PROTOCOL
        and item.get("planned_baseline") == t["baseline"]
        and item.get("planned_layout") == layout
        and item["total"] == t["units"]
        and not item.get("archived"),
        "changed plan",
    )
    move(
        e,
        pid,
        item,
        "EXPERIMENT_RUNNING",
        "BUILD",
        baseline=t["baseline"],
        initial_vectors=encoded,
    )


def check_cases(e, pid, t, cases):
    item = get(e.db, pid, t["id"])
    if item:
        require(
            item["stage"] == "EXPERIMENT_RUNNING"
            and item.get("protocol") == PROTOCOL
            and not item.get("archived")
            and item["case_digest"] == cases_digest(pid, t["id"], cases),
            "changed evaluation",
        )
    return bool(item)


def check_activation(db, pid, t, report, layout):
    item = get(db, pid, t["id"])
    if item:
        require(
            item.get("protocol") == PROTOCOL
            and not item.get("archived")
            and item["stage"] == "VALIDATED"
            and item.get("planned_baseline") == t["baseline"]
            and report.get("case_regressions") == 0
            and report.get("packed", {}).get("case_regressions") == 0
            and item.get("planned_layout") == report["packed"].get("layout") == layout,
            "new trial required",
        )


def record(e, pid, t, name):
    """Part of the same transaction as the verified Atlas operation."""
    item = get(e.db, pid, t["id"])
    if not item or item.get("archived"):
        return
    if name == "MODEL_EVALUATION_COMPLETED":
        result = json.loads(t["assessment"])
        require(
            item["case_digest"] == result["case_digest"]
            and item["baseline"] == t["baseline"]
            and item["planned_layout"] == result["packed"]["layout"],
            "unbound result",
        )
        result["packed"].pop("layout", None)
        stage = "VALIDATED" if result["improved"] else "REJECTED"
        move(
            e,
            pid,
            item,
            stage,
            "EVALUATION",
            candidate=t["candidate"],
            receipt=t["receipt"],
            evaluation={
                k: result[k]
                for k in (
                    "baseline",
                    "candidate",
                    "case_regressions",
                    "case_gains",
                    "packed",
                )
            },
        )
    elif name == "INDEX_SWITCHED":
        if t["state"] == "ACTIVE":
            require(
                t["receipt"] == item["receipt"] and item["candidate"] == t["candidate"],
                "wrong proof",
            )
            move(e, pid, item, "APPROVED", "OWNER_CONFIRMATION")
            move(e, pid, item, "APPLIED", "SWITCHED")
        elif item["stage"] == "APPLIED":
            move(e, pid, item, "ROLLED_BACK", "RESTORED")
    elif name in (
        "INDEX_VALIDATION_FAILED",
        "INDEX_BASE_CHANGED",
        "INDEX_RETIRED",
    ) and item["stage"] in ("VALIDATED", "EXPERIMENT_RUNNING"):
        move(e, pid, item, "REJECTED", name)


def restrict_restored(db):
    """Restored evidence is historical. Keep only the live alias's rollback copy."""
    from . import index_versions as iv

    for (pid,) in db.execute("""SELECT t.project FROM atlas_trial t
        JOIN atlas_proposals p ON p.project=t.project AND p.id=t.id
        WHERE t.state!='ACTIVE'""").fetchall():
        active = iv.alias(db, pid)[1]
        iv.drop(db, pid)
        iv.bump(db, pid, active)
    db.execute(
        "UPDATE atlas_proposals SET body=json_set(body,'$.archived',json('true'))"
    )

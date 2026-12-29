"""One prospective Atlas shadow comparison per independent holdout."""

import hmac
import json
import sqlite3
import time
import unicodedata
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import lab_registry as reg
from . import memory, rag_reference, rag_reports, rag_rerank_trial
from .policy import Strict, require

KIND = "atlas_trial"
SCHEMA = "atlas-prospective-v1"
STEPS = {"READY": {"STARTED", "CANCELLED"}, "STARTED": {"INTERRUPTED", "RECORDED"}}


class Proposal(Strict):
    task: str = Field(pattern=r"^[a-f0-9]{32}$")
    digest: reg.Digest


class Request(Strict):
    action: Literal["register", "run", "cancel", "recover"]
    receipt: reg.Digest | None = None
    proposal: Proposal | None = None
    independent: bool


def methodology():
    """Version the implementation as well as the strategy and runtime settings."""
    import sys

    return reg.sha(
        reg.encode(
            [
                reg.service_digest(),
                list(sys.version_info),
                unicodedata.unidata_version,
                sqlite3.sqlite_version,
            ]
        )
    )


def normalize(query):
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def tag(salt, ns, purpose, data):
    return hmac.digest(salt, reg.encode([KIND, ns, purpose, data]), "sha256").hex()


def holdouts(salt, ns, sample):
    return sorted(
        tag(salt, ns, "question", normalize(q))
        for q in [c.query for c in sample.cases] + sample.calibration
    )


def guard_exploration(e, pid, op, pin):
    if not (Path(pin[1]) / ".git").is_dir():
        return
    ns = reg.scope(e, pid)
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    tags = holdouts(salt, ns, op)
    require(
        not e.db.execute(
            """SELECT 1 FROM lab_holdouts h JOIN lab_objects o
        ON o.scope=h.scope AND o.id=h.trial AND o.kind IN (?,'strata_series') AND o.version=1
        WHERE h.scope=? AND h.tag IN (SELECT value FROM json_each(?))
        AND json_extract(o.body,'$.status') IN ('READY','STARTED')
        AND json_extract(o.body,'$.historical') IS NULL
        AND (o.kind='strata_series' OR json_extract(o.body,'$.policy')=?) LIMIT 1""",
            (KIND, ns, json.dumps(tags), rag_reports.binding(e, pid)[1]),
        ).fetchone(),
        "reserved evaluation",
    )
    return tags


def identity(salt, ns, sample, source):
    # No public hash of low-entropy inputs. Changing labels, order, thresholds,
    # provenance or the advisor cannot buy another attempt on the same questions.
    questions = sorted(normalize(c.query) for c in sample.cases)
    require(
        all(questions) and len(set(questions)) == len(questions), "overlapping cases"
    )
    arm = "budget" if sample.context_budget is not None else "guarded"
    inputs = [[c.model_dump() for c in sample.cases], source.model_dump()]
    if sample.rerank_digest:
        arm = rag_rerank_trial.ARM
        inputs.append(
            [arm, sample.rerank_digest, sample.k, sample.revision, sample.epoch]
        )
    key = tag(salt, ns, "holdout", questions)
    exact = tag(
        salt,
        ns,
        "inputs",
        inputs,
    )
    return key, exact, arm


def proposal_check(e, pid, proposal):
    if proposal:
        _, _, sealed, cleaned = rag_reference.authorized_proposal(
            e, pid, proposal.task, proposal.digest
        )
        require(sealed and not cleaned, "unsealed or retired proposal")


def conditions(arm):
    if arm == rag_rerank_trial.ARM:
        return rag_rerank_trial.conditions()
    require(arm in ("guarded", "budget"), "unknown arm")
    if arm == "budget":
        return {
            "minimum_positive_percent": 10,
            "coverage": "all_relevant",
            "max_false_hits": 0,
            "max_lost_refs": 0,
            "max_larger": 0,
            "max_worse": 0,
        }
    return {
        "minimum_prevented": 1,
        "max_lost_relevant": 0,
        "max_metric_losses": 0,
        "min_answered": 1,
    }


def decision(report, arm):
    # Aggregate numbers are derived exclusively from the service's own replay.
    if arm == rag_rerank_trial.ARM:
        return rag_rerank_trial.decision(report)
    base = report["arms"]["current"]
    candidate = report["arms"][arm]
    require(report["controls"] > 0 and report["positives"] >= 2, "missing controls")
    preserved = not any(m["loss"] for m in candidate["delta"].values())
    if arm == "budget":
        b = report["budget"]
        before = b["baseline_bytes"] - b["control_before"]
        saved = before - (b["candidate_bytes"] - b["control_after"])
        require(b["controls"] == report["controls"], "missing observations")
        met = (
            b["outcome"] == "REVIEW_SAMPLE"
            and preserved
            and before > 0
            and saved * 100 >= before * conditions(arm)["minimum_positive_percent"]
        )
        evidence = {"positive_before": before, "positive_saved": saved}
    else:
        g = report["guard"]
        prevented = base["false_hits"] - candidate["false_hits"]
        require(prevented == g["prevented_false_hits"], "inconsistent transitions")
        met = (
            preserved
            and not g["lost_relevant"]
            and g["baseline_answered"] > 0
            and prevented >= 1
        )
        evidence = {"prevented": prevented, "lost_relevant": g["lost_relevant"]}
    return evidence | {"verdict": "REVIEW_REQUIRED" if met else "NOT_MET"}


def history(e, ns, key):
    return [
        (v, status, sha)
        for v, status, sha in e.db.execute(
            "SELECT version,status,digest FROM lab_history WHERE scope=? AND kind=? AND id=? ORDER BY seq LIMIT 4",
            (ns, KIND, key),
        )
    ]


def load(e, ns, key, *, archive=False):
    row = e.db.execute(
        "SELECT digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=1",
        (ns, KIND, key),
    ).fetchone()
    audit = history(e, ns, key)
    if not row:
        require(not audit, "lost registration")
        return None, None
    sha, body = row
    raw = reg.read(e.root, ns, sha)
    plan = json.loads(raw, object_pairs_hook=reg.unique)
    obj = json.loads(body, object_pairs_hook=reg.unique)
    historical = obj.pop("historical", False)
    if historical:
        require(archive and historical is True, "historical trial")
        body = reg.encode(obj).decode()
    require(
        plan["scope"] == ns
        and plan["id"] == key
        and plan["kind"] == KIND
        and plan["schema"] == SCHEMA
        and all(
            e.db.execute(
                "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=? AND trial=?",
                (ns, token, key),
            ).fetchone()
            for token in plan["holdouts"]
        )
        and body
        == reg.encode(metadata(plan, sha, obj["status"], obj.get("report"))).decode()
        and (obj["status"] == "RECORDED") == ("report" in obj)
        and obj["status"]
        in {"READY", "STARTED", "CANCELLED", "INTERRUPTED", "RECORDED"},
        "invalid receipt",
    )
    states = ["READY"]
    if obj["status"] in ("INTERRUPTED", "RECORDED"):
        states.append("STARTED")
    if obj["status"] != "READY":
        states.append(obj["status"])
    require(audit == [(1, status, sha) for status in states], "invalid trial history")
    if historical:
        obj["historical"] = True
    return plan, obj


def metadata(plan, digest, status, report=None):
    obj = {
        "version": 1,
        "id": plan["id"],
        "policy": plan["policy"],
        "status": status,
        "digest": digest,
    }
    if report:
        obj["report"] = report
    return obj


def transition(e, pid, plan, obj, status, report=None):
    ns = plan["scope"]
    require(
        e.db.in_transaction
        and status in STEPS.get(obj["status"], ())
        and (status == "RECORDED") == bool(report),
        "spent trial",
    )
    updated = metadata(plan, obj["digest"], status, report)
    require(
        e.db.execute(
            """UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=1 AND digest=? AND body=?""",
            (
                reg.encode(updated).decode(),
                ns,
                KIND,
                plan["id"],
                obj["digest"],
                reg.encode(obj).decode(),
            ),
        ).rowcount
        == 1,
        "lost trial",
    )
    reg.event(e, pid, ns, KIND, updated)
    return updated


def public(plan, obj):
    return {
        k: plan[k]
        for k in (
            "schema",
            "created",
            "candidate",
            "conditions",
            "methodology",
            "baseline_bytes",
            "candidate_bytes",
            "k",
            "cases",
            "controls",
            "revision",
            "epoch",
            "snapshot",
            "linked",
        )
    } | {
        **(
            {k: plan["pilot"][k] for k in ("model_digest", "model_version", "limit")}
            if "pilot" in plan
            else {}
        ),
        "receipt": obj["digest"],
        "status": obj["status"],
        **({"archive_version": obj["report"]["version"]} if "report" in obj else {}),
    }


@asynccontextmanager
async def session(e, pid, op, pin):
    # Keep process ownership across awaits. A stale STARTED claim is consumed,
    # including after a hard crash. Never retry a measurement on reconnection.
    with e.lock("atlas-trial"):
        if op.trial:
            ns = reg.scope(e, pid)
            # No other Atlas owner holds the lock, so a STARTED row is stale.
            with e.transaction():
                for (key,) in e.db.execute(
                    """SELECT id FROM lab_objects WHERE scope=? AND kind=?
                        AND json_extract(body,'$.status')='STARTED' AND json_extract(body,'$.historical') IS NULL""",
                    (ns, KIND),
                ).fetchall():
                    plan, obj = load(e, ns, key)
                    transition(e, pid, plan, obj, "INTERRUPTED")
        else:
            explored = guard_exploration(e, pid, op, pin)
        active = []
        try:
            yield active
            if not op.trial and explored:
                # Normal exploratory comparisons are private by default. Keep
                # only a bounded in-process guard, no durable query tracking.
                if not hasattr(e, "atlas_explored"):
                    e.atlas_explored = deque(maxlen=1024)
                e.atlas_explored.extend(explored)
        finally:
            if active:
                plan, obj = active
                e.assert_current()
                with e.transaction():
                    transition(e, pid, plan, obj, "INTERRUPTED")


async def declare(e, pid, op, source, bound, pin, authorize, active):
    from . import index_versions as iv
    from . import rag_compare as rc

    req = op.trial
    require(
        req.independent
        and op.archive
        and not (op.rerank_digest and op.context_budget)
        and not op.calibration
        and any(c.no_answer for c in op.cases)
        and (op.context_budget is None or op.context_budget < rc.BUDGET)
        and (req.action in ("register", "recover")) == (req.receipt is None),
        "incompatible plan",
    )
    rc.validate_queries(op)
    ns, stamp = bound
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    tags = holdouts(salt, ns, op)
    key, exact, arm = identity(salt, ns, op, source)
    if req.action == "recover":
        # The approved model may have been retired while the form was closed.
        # Recover only a receipt, never run or rebind an old trial.
        authorize()
        e.assert_current()
        with e.transaction():
            plan, obj = load(e, ns, key)
            require(
                plan
                and plan["policy"] == stamp
                and plan["candidate"] == rag_rerank_trial.ARM
                and not (op.context_budget or op.rerank_digest)
                and rag_reports.binding(e, pid) == bound,
                "unavailable rerank receipt",
            )
            requested = op.model_copy(
                update={"rerank_digest": plan["pilot"]["model_digest"]}
            )
            require(
                identity(salt, ns, requested, source)[1] == plan["inputs"],
                "different inputs",
            )
            return public(plan, obj)
    if req.action == "cancel":
        authorize()
        e.assert_current()
        with e.transaction():
            plan, obj = load(e, ns, key)
            require(
                plan
                and plan["policy"] == stamp
                and plan["inputs"] == exact
                and obj["digest"] == req.receipt,
                "wrong receipt",
            )
            if obj["status"] == "READY":
                obj = transition(e, pid, plan, obj, "CANCELLED")
            return public(plan, obj)
    await memory.pre_dispatch(e, pid, pin, op.revision, False)
    sequence = rc.database_version(e.db)
    expected = await memory.bounded_read(rc.verify, e.root, pid, pin, op)
    extra = {}
    if op.rerank_digest:
        from . import rag_shadow

        extra = await rag_shadow.prepare(e, pid, op, expected)
    method = await memory.bounded_read(methodology)
    await memory.pre_dispatch(e, pid, pin, op.revision, False)
    authorize()
    e.assert_current()
    with e.transaction():
        require(
            sequence == rc.database_version(e.db)
            and rag_reports.binding(e, pid) == bound,
            "changed snapshot",
        )
        iv.binding(e, pid, pin, op.revision)
        proposal_check(e, pid, req.proposal)
        old, obj = load(e, ns, key)
        plan = {
            "kind": KIND,
            "schema": SCHEMA,
            "scope": ns,
            "id": key,
            "policy": stamp,
            "inputs": exact,
            "holdouts": tags,
            "proposal": req.proposal.model_dump() if req.proposal else None,
            "linked": bool(req.proposal),
            "protocol": rc.PROTOCOL,
            "methodology": method,
            "sqlite": sqlite3.sqlite_version,
            "space": iv.space(),
            "snapshot": expected["snapshot"],
            "fts": expected["fts"],
            "revision": op.revision,
            "epoch": op.epoch,
            "k": op.k,
            "cases": len(op.cases),
            "controls": sum(c.no_answer for c in op.cases),
            "candidate": arm,
            "conditions": conditions(arm),
            "baseline_bytes": None if extra else rc.BUDGET,
            "candidate_bytes": None if extra else op.context_budget or rc.BUDGET,
            **extra,
            "created": old["created"] if old else time.time(),
        }
        if not old:
            require(req.action == "register", "missing plan")
            require(
                set(tags).isdisjoint(getattr(e, "atlas_explored", ())),
                "questions already evaluated",
            )
            require(
                not e.db.execute(
                    "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag IN (SELECT value FROM json_each(?))",
                    (ns, json.dumps(tags + [""])),
                ).fetchone(),
                "previously reserved questions",
            )
            e.db.executemany(
                "INSERT INTO lab_holdouts VALUES(?,?,?)",
                [(ns, item, key) for item in tags],
            )
            if extra:
                rag_shadow.check_admission(e, pid, plan["pilot"])
            obj = metadata(plan, reg.put(e.root, ns, reg.encode(plan)), "READY")
            reg.register(e, pid, ns, KIND, obj)
        else:
            require(
                old == plan and (req.receipt is None or req.receipt == obj["digest"]),
                "plan changed",
            )
        launch = req.action == "run" and obj["status"] == "READY"
        if launch:
            from . import local_order

            require(local_order.present(), "device unavailable")
            if extra:
                rag_shadow.check_admission(e, pid, plan["pilot"])
            obj = transition(e, pid, plan, obj, "STARTED")
    if launch:
        active.extend([plan, obj])
    return public(plan, obj)


def match_report(plan, report):
    if plan["candidate"] == rag_rerank_trial.ARM:
        require(
            all(
                plan["pilot"][key] == report[key]
                for key in ("benchmark", "limit", "model_digest")
            ),
            "wrong model",
        )
    require(
        all(
            report[key] == plan[key]
            for key in (
                "snapshot",
                "protocol",
                "revision",
                "epoch",
                "cases",
                "controls",
                "fts",
                "k",
            )
        ),
        "different snapshot",
    )


def attach(active, report):
    plan, obj = active
    match_report(plan, report)
    report["trial"] = public(plan, obj) | {
        "status": "RECORDED",
        **decision(report, plan["candidate"]),
    }


def finish(e, pid, req, active, archive):
    plan, obj = active
    e.assert_current()
    proposal_check(e, pid, req.proposal)
    require(
        load(e, plan["scope"], plan["id"]) == (plan, obj),
        "trial changed",
    )
    transition(
        e,
        pid,
        plan,
        obj,
        "RECORDED",
        {"version": archive["version"], "digest": archive["digest"]},
    )


def verify_archive(e, ns, meta, sha, report):
    plan, obj = load(e, ns, meta["registration"], archive=True)
    require(
        plan
        and obj["status"] == "RECORDED"
        and obj["report"] == {"version": meta["version"], "digest": sha}
        and plan["policy"] == meta["policy"]
        and plan["snapshot"] == report["snapshot"]
        and plan["conditions"] == conditions(plan["candidate"]),
        "unbound trial report",
    )
    match_report(plan, report)
    expected = public(plan, obj)
    expected.pop("archive_version")
    require(
        report["trial"] == expected | decision(report, plan["candidate"]),
        "invalid trial decision",
    )
    if obj.get("historical"):
        report["trial"]["historical"] = True

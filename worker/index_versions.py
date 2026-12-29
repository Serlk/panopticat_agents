"""One Atlas challenger and reversible materialized switch per authorized Git snapshot."""

import hashlib
import json
import marshal
import math
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import atlas, index_proposals, lab_metrics, local_order, memory
from . import embedding_profiles as ep
from .lab_workloads import Busy, immediate
from .policy import Strict, require

MAX_UNITS = 8192
MAX_TRIALS = 4
TTL = 7 * 86400
SCHEMA = (
    index_proposals.SCHEMA
    + """
CREATE TABLE IF NOT EXISTS atlas_alias(
 project TEXT PRIMARY KEY,epoch INTEGER NOT NULL,active TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS atlas_trial(
 project TEXT PRIMARY KEY,id TEXT UNIQUE NOT NULL, parent TEXT NOT NULL,
 pin TEXT NOT NULL,revision TEXT NOT NULL,space TEXT NOT NULL,
 state TEXT NOT NULL, started REAL NOT NULL,mode TEXT NOT NULL,
 units INTEGER NOT NULL, baseline TEXT NOT NULL, candidate TEXT, assessment TEXT, receipt TEXT);
CREATE TABLE IF NOT EXISTS atlas_variant(
 project TEXT NOT NULL,path TEXT NOT NULL,seq INTEGER NOT NULL,
 digest TEXT NOT NULL, original BLOB, proposal BLOB, PRIMARY KEY(project,path,seq));
CREATE INDEX IF NOT EXISTS atlas_missing ON atlas_variant(project,path,seq) WHERE proposal IS NULL;
CREATE INDEX IF NOT EXISTS atlas_duplicate ON atlas_variant(project,digest);
"""
)


class Case(Strict):
    query: str = Field(min_length=1, max_length=240)
    path: str = Field(min_length=1, max_length=512)


class Control(Strict):
    action: Literal[
        "propose",
        "plan",
        "reject",
        "extend",
        "rebuild",
        "evaluate",
        "activate",
        "rollback",
        "retire",
    ]
    revision: str = Field(pattern="^([a-f0-9]{40}|[a-f0-9]{64})$")
    epoch: int = Field(ge=0)
    id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    receipt: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    proposal: str | None = Field(
        default=None, pattern="^(?:[a-f0-9]{32}|[a-f0-9]{64})$"
    )
    confirmed: bool
    cases: list[Case] = Field(default_factory=list, max_length=8)


def alias(db, pid):
    row = db.execute(
        "SELECT epoch,active FROM atlas_alias WHERE project=?", (pid,)
    ).fetchone()
    return tuple(row) if row else (0, "original")


def bump(db, pid, active):
    db.execute(
        """INSERT INTO atlas_alias VALUES(?,1,?) ON CONFLICT(project)
      DO UPDATE SET epoch=epoch+1,active=excluded.active""",
        (pid, active),
    )


def trial(db, pid):
    row = db.execute("SELECT * FROM atlas_trial WHERE project=?", (pid,)).fetchone()
    return dict(row) if row else None


def drop(db, pid):
    db.execute("DELETE FROM atlas_variant WHERE project=?", (pid,))
    db.execute("DELETE FROM atlas_trial WHERE project=?", (pid,))


def invalidate(db, pid):
    if trial(db, pid) or alias(db, pid)[0]:
        drop(db, pid)
        bump(db, pid, "original")


def revision_changed(e, pid):
    # Existing vectors survive a Git refresh for unchanged blobs. Preserve
    # their approved lineage. Old rollback data must not be used on new HEAD.
    epoch, active = alias(e.db, pid)
    t = trial(e.db, pid)
    if epoch or t:
        drop(e.db, pid)
        bump(e.db, pid, active)
        if t:
            emit(e, pid, t, "INDEX_BASE_CHANGED")


def space():
    return ep.digest(
        [
            ep.SPACE,
            ep.INDEXES["structure-v1:memory-v3"],
            atlas.VERSION,
            "atlas-documents-v1",
        ]
    )


def binding(e, pid, pin, rev):
    atlas.check_policy(e)
    require(ep.compatible(e) and atlas.fresh(e, pid, pin, rev), "incompatible index")
    return atlas.fingerprint(pin)


def pinned(e, pid, pin, rev, token, ident):
    require(alias(e.db, pid)[0] == token, "index switched")
    stamp = binding(e, pid, pin, rev)
    t = trial(e.db, pid)
    require(
        t
        and t["id"] == ident
        and t["pin"] == stamp
        and t["revision"] == rev
        and t["space"] == space(),
        "trial changed",
    )
    return t


def status(e, pid, pin, rev):
    epoch, active = alias(e.db, pid)
    result = {"epoch": epoch, "active": active, "limit": MAX_UNITS}
    if not atlas.fresh(e, pid, pin, rev) or not ep.compatible(e):
        return result
    t = trial(e.db, pid)
    if (
        t
        and t["pin"] == atlas.fingerprint(pin)
        and t["revision"] == rev
        and t["space"] == space()
    ):
        result["trial"] = {
            k: t[k]
            for k in (
                "id",
                "parent",
                "state",
                "started",
                "units",
                "mode",
                "receipt",
                "space",
            )
        }
        evaluation = json.loads(t["assessment"]) if t["assessment"] else None
        if evaluation:
            evaluation.pop("case_digest", None)
            evaluation.get("packed", {}).pop("layout", None)
        result["trial"].update(
            ready=e.db.execute(
                "SELECT count(*) FROM atlas_variant WHERE project=? AND proposal IS NOT NULL",
                (pid,),
            ).fetchone()[0],
            evaluation=evaluation,
        )
    return result


def emit(e, pid, t, name):
    index_proposals.record(e, pid, t, name)
    e.emit(
        name,
        project=pid,
        source="atlas",
        payload={
            "generation": t["id"],
            "state": t["state"],
            "epoch": alias(e.db, pid)[0],
            "units": t["units"],
        },
    )


def dataset(db, pid, *, rowids=False):
    return db.execute(
        f"""SELECT u.path,u.seq,u.kind,u.line,u.last,u.symbol,u.refs,u.keywords,u.digest,
         f.oid,f.size,f.state,v.digest,u.vector,v.original,v.proposal{",u.rowid" if rowids else ""}
         FROM rag_units u LEFT JOIN rag_files f USING(project,path)
         LEFT JOIN atlas_variant v USING(project,path,seq)
         WHERE u.project=? ORDER BY u.path,u.seq LIMIT ?""",
        (pid, MAX_UNITS + 1),
    )


def update_hash(h, header, blob, *, allow_missing):
    if blob is None or blob == b"":
        require(allow_missing, "missing vector")
    else:
        memory.unpack(blob)
    h.update(header)
    h.update(b"-" if blob is None else b"0" if blob == b"" else b"1" + blob)


def replay_layout(db, pid):
    """Row IDs break nearest-neighbour ties. Also bind the actual lookup mode."""
    from . import postings, rag_compare

    rows = db.execute(
        "SELECT rowid FROM main.rag_units WHERE project=? ORDER BY path,seq LIMIT ?",
        (pid, MAX_UNITS + 1),
    )
    order = [row[0] for row in rows]
    require(0 < len(order) <= MAX_UNITS, "invalid replay size")
    return ep.digest(
        [rag_compare.PROTOCOL, rag_compare.BUDGET, postings.available(db), order]
    )


def sequence(e):
    from .rag_compare import database_version

    e.assert_current()
    return (
        e.db,
        database_version(e.db),
        e.db.execute("PRAGMA main.schema_version").fetchone()[0],
    )


def projection(db, pid):
    """Short-lived equality check for two SQLite snapshots in this process only."""
    from . import postings

    stamp = hashlib.sha256()
    for n, row in enumerate(dataset(db, pid, rowids=True), 1):
        require(n <= MAX_UNITS, "index too large")
        # Only encode SQLite scalar tuples. Format 2 has explicit types and
        # lengths without object-reference sharing. Never load serialized data.
        stamp.update(marshal.dumps(tuple(row), 2))
    return (
        stamp.digest(),
        postings.available(db),
        trial(db, pid),
        alias(db, pid),
        db.execute(
            "SELECT count(*) FROM atlas_variant WHERE project=?", (pid,)
        ).fetchone()[0],
        bool(
            db.execute(
                "SELECT 1 FROM rag_files WHERE project=? AND state='pending' LIMIT 1",
                (pid,),
            ).fetchone()
        ),
    )


async def checked_write(e, read, args, guard, write, *, on_change=None):
    """No awaits under the write lock. Bound retries even on a busy event bus."""
    pid = args[0]
    original = None
    for attempt in range(2):
        token = sequence(e)
        proof, stamp = await memory.bounded_read(
            read, e.root, pid, bool(attempt), *args[1:]
        )
        if attempt:
            require(proof == original, "baseline advanced")
        original = proof
        await guard()
        with immediate(e):
            current = sequence(e)
            if token == current:
                return write(proof)
            if on_change:
                on_change(proof)
            if attempt:
                # A second unrelated WAL commit need not discard the final
                # encoder batch. Verify this exact read set in the writer.
                if (
                    token[0] is not current[0]
                    or token[2] != current[2]
                    or stamp is None
                    or projection(e.db, pid) != stamp
                ):
                    raise Busy()
                return write(proof)
    raise Busy()


def planned_baseline(root, pid, capture):
    """Match checksum's original side before the candidate exists, off the event loop."""
    from .rag_compare import snapshot

    with snapshot(root) as db:
        require(
            not db.execute(
                "SELECT 1 FROM rag_files WHERE project=? AND state='pending' LIMIT 1",
                (pid,),
            ).fetchone(),
            "index parsing",
        )
        h = hashlib.sha256()
        n = 0
        for row in dataset(db, pid):
            n += 1
            require(row[11] == "ready" and n <= MAX_UNITS, "incomplete baseline")
            update_hash(
                h, ep.digest(list(row[:12])).encode(), row[13], allow_missing=True
            )
        require(n, "empty baseline")
        proof = h.hexdigest(), replay_layout(db, pid), index_proposals.coverage(db, pid)
        return proof, projection(db, pid) if capture else None


def checksum(db, pid, t, *, complete, pending=None):
    """Bind all chunk metadata, Git blobs, NULL vs skipped and exact vector bytes."""
    require(
        not db.execute(
            "SELECT 1 FROM rag_files WHERE project=? AND state='pending' LIMIT 1",
            (pid,),
        ).fetchone(),
        "index parsing",
    )
    require(
        db.execute(
            "SELECT count(*) FROM atlas_variant WHERE project=?", (pid,)
        ).fetchone()[0]
        == t["units"],
        "incomplete trial",
    )
    before = hashlib.sha256()
    after = hashlib.sha256()
    n = 0
    for row in dataset(db, pid):
        n += 1
        raw, original, proposal = row[-3:]
        require(
            row[11] == "ready"
            and row[8] == row[12]
            and raw == (proposal if t["state"] == "ACTIVE" else original),
            "source changed",
        )
        if pending and proposal is None:
            proposal = pending.get(row[8])
        header = ep.digest(list(row[:12])).encode()
        update_hash(before, header, original, allow_missing=True)
        update_hash(after, header, proposal, allow_missing=not complete)
    require(n == t["units"] and 0 < n <= MAX_UNITS, "changed units")
    return before.hexdigest(), after.hexdigest()


def verified_trial(root, pid, capture, t, pending=None):
    """Project the final digest-wide updates in memory. Publish only in the writer."""
    from .rag_compare import snapshot

    with snapshot(root) as db:
        require(trial(db, pid) == t, "trial changed")
        before, after = checksum(db, pid, t, complete=True, pending=pending)
        require(before == t["baseline"], "trial changed")
        if pending:
            require(
                t["state"] == "BUILDING" and t["candidate"] is None, "unexpected batch"
            )
        else:
            require(after == t["candidate"], "trial changed")
        return (after, replay_layout(db, pid)), projection(db, pid) if capture else None


def begin(e, pid, pin, rev, op, proof):
    stamp = binding(e, pid, pin, rev)
    epoch, active = alias(e.db, pid)
    require(
        op.epoch == epoch
        and op.id is None
        and not trial(e.db, pid)
        and e.db.execute("SELECT count(*) FROM atlas_trial").fetchone()[0] < MAX_TRIALS,
        "trial capacity",
    )
    require(
        local_order.enabled(e) and local_order.present() and not e.options()["paused"],
        "offline",
    )
    current = index_proposals.coverage(e.db, pid)
    n, ready, _ = current
    require(
        0 < n <= MAX_UNITS and (op.action == "rebuild" or ready < n), "no eligible work"
    )
    baseline, layout, coverage = proof
    require(
        coverage == current
        and not e.db.execute(
            "SELECT 1 FROM atlas_variant WHERE project=? LIMIT 1", (pid,)
        ).fetchone(),
        "incomplete trial",
    )
    ident = op.proposal or uuid.uuid4().hex
    copied = e.db.execute(
        """INSERT INTO atlas_variant
       SELECT project,path,seq,digest,vector,CASE WHEN ? AND length(vector)=1024 THEN vector END
       FROM rag_units WHERE project=?""",
        (op.action == "extend", pid),
    ).rowcount
    require(copied == n, "incomplete trial")
    e.db.execute(
        """INSERT INTO atlas_trial VALUES(?,?,?,?,?,?,'BUILDING',?,?,?,?,NULL,NULL,NULL)""",
        (pid, ident, active, stamp, rev, space(), time.time(), op.action, n, baseline),
    )
    if op.proposal:
        index_proposals.start(e, pid, trial(e.db, pid), epoch, ready, layout)
    bump(e.db, pid, active)
    emit(e, pid, trial(e.db, pid), "INDEX_BUILD_STARTED")


def expire(e, pid, t):
    # Reclaim abandoned challengers only. Never expire an active rollback copy.
    if t["state"] != "ACTIVE" and t["started"] + TTL < time.time():
        with immediate(e):
            drop(e.db, pid)
            bump(e.db, pid, t["parent"])
            emit(e, pid, t, "INDEX_RETIRED")
        return True
    return False


async def advance(e, pid, t, pin, rev, git, *, background=False):
    with admitted(e, pid):
        return await advance_batch(e, pid, t, pin, rev, git, background=background)


async def advance_batch(e, pid, t, pin, rev, git, *, background=False):
    ident = t["id"]
    epoch = alias(e.db, pid)[0]

    def current():
        item = pinned(e, pid, pin, rev, epoch, ident)
        require(item["state"] == "BUILDING", "not building")

    async def guard():
        await memory.pre_dispatch(e, pid, pin, rev, False)
        current()

    async def dispatch():
        await guard()
        if background and not atlas.idle(e):
            raise Busy()

    current()
    rows = e.db.execute(
        """SELECT v.path,f.oid,f.size,v.digest,u.line,u.last AS end_line,u.symbol,u.refs
        FROM atlas_variant v JOIN rag_units u USING(project,path,seq,digest)
        JOIN rag_files f USING(project,path)
        WHERE v.project=? AND v.proposal IS NULL AND f.state='ready'
        ORDER BY v.path,v.seq LIMIT 8""",
        (pid,),
    ).fetchall()

    page = atlas.page_of(dict.fromkeys((r[0], r[1], r[2]) for r in rows))
    labels = await memory.bounded_read(atlas.labels_for, git, page, rows)
    require(
        labels
        and set(labels)
        == {r["digest"] for r in rows if r["path"] in {p[0] for p in page}},
        "unrecoverable labels",
    )
    await guard()
    blobs = await memory.leased_embed(
        e,
        [{"task": "document", "text": text} for text in labels.values()],
        priority=2,
        guard=dispatch,
    )
    await guard()
    batch = dict(zip(labels, blobs, strict=True))
    for blob in batch.values():
        memory.unpack(blob)

    def store(proof):
        current()
        require(memory.scope(e, pid, False)[0] == pin, "scope changed")
        if e.options()["paused"]:
            raise Busy()
        require(trial(e.db, pid) == t, "trial changed")
        for digest, blob in batch.items():
            require(
                e.db.execute(
                    "UPDATE atlas_variant SET proposal=? WHERE project=? AND digest=? AND proposal IS NULL",
                    (blob, pid, digest),
                ).rowcount,
                "unexpected duplicate",
            )
        remaining = e.db.execute(
            "SELECT 1 FROM atlas_variant WHERE project=? AND proposal IS NULL LIMIT 1",
            (pid,),
        ).fetchone()
        require(bool(remaining) == (proof is None), "changed batch")
        if proof is not None:
            e.db.execute(
                "UPDATE atlas_trial SET state='READY',candidate=? WHERE project=?",
                (proof[0], pid),
            )
            emit(e, pid, trial(e.db, pid), "INDEX_BUILD_COMPLETED")

    # A digest can occur in more than one unit. Checking just the page length
    # would either skip final validation or start it a batch too early.
    more = e.db.execute(
        """SELECT 1 FROM atlas_variant WHERE project=? AND proposal IS NULL
        AND digest NOT IN (SELECT value FROM json_each(?)) LIMIT 1""",
        (pid, json.dumps(list(batch))),
    ).fetchone()
    if more:
        with immediate(e):
            store(None)
    else:
        await checked_write(e, verified_trial, (pid, t, batch), guard, store)
    return len(labels)


def paired_metrics(arms):
    report = {}
    for name, results in zip(("baseline", "candidate"), arms, strict=True):
        report[name] = {
            k: math.fsum(r[k] for r in results) / len(results)
            for k in lab_metrics.METRIC_NAMES
        }
    pairs = list(zip(*arms, strict=True))
    report["case_regressions"] = sum(b["mrr"] < a["mrr"] for a, b in pairs)
    report["case_gains"] = sum(b["mrr"] > a["mrr"] for a, b in pairs)
    return report


def packed_replay(db, pid, cases, queries):
    """The same FTS rows and query vectors, substituting only the candidate column."""
    from . import briefing, rag_compare

    arms = []
    sizes = []
    capped = 0
    for candidate in (False, True):
        if candidate:
            # This dedicated mode=ro connection closes immediately after the replay.
            # No copy of the DB, persistent writes, changes to row IDs or FTS rebuild.
            db.execute("""CREATE TEMP VIEW rag_units AS
                SELECT u.rowid AS rowid,u.project,u.path,u.seq,u.kind,u.line,u.last,
                       u.symbol,u.refs,u.keywords,u.digest,v.proposal AS vector
                FROM main.rag_units u JOIN main.atlas_variant v
                USING(project,path,seq,digest)""")
        results = []
        size = 0
        for case, q in zip(cases, queries, strict=True):
            rows, limited = rag_compare.rank(db, pid, case.query, q, "current", 5)
            capped += int(limited)
            results.append(
                lab_metrics.ranking_metrics(
                    {case.path: 1}, [r["path"] for r in rows], 5
                )
            )
            size += len(briefing.encode(rows).encode())
        arms.append(results)
        sizes.append(size)
    return paired_metrics(arms) | {
        "protocol": rag_compare.PROTOCOL,
        "budget": rag_compare.BUDGET,
        "baseline_bytes": sizes[0],
        "candidate_bytes": sizes[1],
        "capped": capped,
    }


def assess(root, pid, t, cases, vectors, tracked=False):
    queries = [memory.unpack(v) for v in vectors]
    require(len(queries) == len(cases), "incomplete evaluation")
    scores = [({}, {}) for _ in queries]
    with closing(
        sqlite3.connect(
            (root / "state.sqlite").as_uri() + "?mode=ro", uri=True, timeout=0.5
        )
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("BEGIN")
        require(
            checksum(db, pid, t, complete=True) == (t["baseline"], t["candidate"]),
            "trial changed",
        )
        for path, original, proposal in db.execute(
            "SELECT path,original,proposal FROM atlas_variant WHERE project=?", (pid,)
        ):
            for idx, blob in enumerate((original, proposal)):
                if blob:
                    v = memory.unpack(blob)
                    for q, arms in zip(queries, scores, strict=True):
                        arms[idx][path] = max(
                            arms[idx].get(path, -2), math.sumprod(q, v)
                        )
        packed = None
        if tracked:
            packed = packed_replay(db, pid, cases, queries)
            packed["layout"] = replay_layout(db, pid)
    report = {
        "cases": len(cases),
        "protocol": "max-cosine-path-k5-v1",
        "case_digest": index_proposals.cases_digest(pid, t["id"], cases),
    }
    if packed:
        report["packed"] = packed
    arms = []
    for arm in (0, 1):
        results = []
        for c, pair in zip(cases, scores, strict=True):
            values = pair[arm]
            ids = sorted(values, key=lambda path: (-values[path], path))[:5]
            results.append(lab_metrics.ranking_metrics({c.path: 1}, ids, 5))
        arms.append(results)
    report.update(paired_metrics(arms))
    a, b = report["baseline"], report["candidate"]
    report["improved"] = b["mrr"] > a["mrr"] and all(b[k] >= a[k] for k in a)
    return report


def receipt(t, epoch, assessment):
    return ep.digest(
        [
            t[key]
            for key in (
                "project",
                "id",
                "parent",
                "pin",
                "revision",
                "space",
                "baseline",
                "candidate",
            )
        ]
        + [epoch, assessment]
    )


def validate_cases(e, pid, cases, *, planning=False):
    require(
        len({c.query.strip().casefold() for c in cases}) == len(cases) >= 2
        and len({c.path for c in cases}) >= 2,
        "need distinct cases",
    )
    for case in cases:
        require(
            memory.safe(case.query)
            and case.query.strip()
            and e.db.execute(
                "SELECT 1 FROM rag_units WHERE project=? AND path=?"
                if planning
                else "SELECT 1 FROM atlas_variant WHERE project=? AND path=?",
                (pid, case.path),
            ).fetchone(),
            "unknown target",
        )


async def evaluate(e, pid, pin, rev, op, authorize):
    t = pinned(e, pid, pin, rev, op.epoch, op.id)
    require(t["state"] in ("READY", "EVALUATED") and local_order.present(), "not ready")
    validate_cases(e, pid, op.cases)
    tracked = index_proposals.check_cases(e, pid, t, op.cases)

    async def guard():
        await memory.pre_dispatch(e, pid, pin, rev, False)
        authorize()
        require(memory.scope(e, pid, False)[0] == pin, "changed evaluation scope")
        require(pinned(e, pid, pin, rev, op.epoch, op.id) == t, "evaluation changed")

    await guard()
    vectors = await memory.leased_embed(
        e,
        [{"task": "query", "text": c.query} for c in op.cases],
        priority=2,
        guard=guard,
    )
    token = sequence(e)
    result = await memory.bounded_read(
        assess, e.root, pid, t, op.cases, vectors, tracked
    )
    await guard()

    def record():
        require(memory.scope(e, pid, False)[0] == pin, "scope changed")
        if e.options()["paused"]:
            raise Busy()
        require(
            pinned(e, pid, pin, rev, op.epoch, op.id) == t
            and index_proposals.check_cases(e, pid, t, op.cases) == tracked,
            "evaluation changed",
        )
        if tracked and (
            result["case_regressions"] or result["packed"]["case_regressions"]
        ):
            result["improved"] = False
        proof = receipt(t, op.epoch, result)
        e.db.execute(
            "UPDATE atlas_trial SET assessment=?,receipt=?,state='EVALUATED' WHERE project=?",
            (json.dumps(result), proof, pid),
        )
        emit(e, pid, trial(e.db, pid), "MODEL_EVALUATION_COMPLETED")

    with immediate(e):
        if sequence(e) == token:
            return record()

    # An unrelated heartbeat during a long replay must not repeat inference.
    def publish(proof):
        if tracked:
            require(result["packed"]["layout"] == proof[1], "layout changed")
        record()

    await checked_write(e, verified_trial, (pid, t), guard, publish)


def switch(e, pid, t, op, proof):
    active = op.action == "activate"
    epoch, current = alias(e.db, pid)
    require(
        t["state"] == ("EVALUATED" if active else "ACTIVE")
        and current == (t["parent"] if active else t["id"]),
        "wrong version",
    )
    report = json.loads(t["assessment"])
    require(
        report["improved"] is True
        and op.receipt
        == t["receipt"]
        == receipt(t, epoch if active else epoch - 1, report),
        "evaluation or confirmation changed",
    )
    require(proof[0] == t["candidate"], "trial changed")
    if active:
        index_proposals.check_activation(e.db, pid, t, report, proof[1])
    col = "proposal" if active else "original"
    e.db.execute(
        f"""UPDATE rag_units AS u SET vector=v.{col} FROM atlas_variant AS v
       WHERE v.project=? AND v.project=u.project AND u.path=v.path AND u.seq=v.seq AND u.digest=v.digest
       AND u.vector IS NOT v.{col}""",
        (pid,),
    )
    matched = e.db.execute(
        f"""SELECT count(*) FROM atlas_variant v JOIN rag_units u
                USING(project,path,seq,digest) WHERE v.project=? AND u.vector IS v.{col}""",
        (pid,),
    ).fetchone()[0]
    require(matched == t["units"], "incomplete switch")
    state = "ACTIVE" if active else "ROLLED_BACK"
    e.db.execute("UPDATE atlas_trial SET state=? WHERE project=?", (state, pid))
    bump(e.db, pid, t["id"] if active else t["parent"])
    emit(e, pid, t | {"state": state}, "INDEX_SWITCHED")


@contextmanager
def admitted(e, pid):
    # Avoid queueing unbounded full scans on the default thread pool. Other
    # projects can proceed up to the existing trial limit.
    active = getattr(e, "index_controls", None)
    if active is None:
        active = e.index_controls = set()
    if pid in active or len(active) >= MAX_TRIALS:
        raise Busy()
    active.add(pid)
    try:
        yield
    finally:
        active.remove(pid)


async def perform(e, pid, op, authorize):
    with admitted(e, pid):
        return await perform_control(e, pid, op, authorize)


async def perform_control(e, pid, op, authorize):
    require(
        op.confirmed
        and (not op.cases or op.action in ("plan", "evaluate"))
        and (not op.proposal or op.action in ("propose", "plan", "reject", "extend")),
        "confirmation required",
    )
    pin, _, git, _ = memory.scope(e, pid, False)
    rev = await memory.bounded_read(memory.head, git)
    require(op.revision == rev, "revision changed")
    await atlas.validate(e, pid, pin, rev)
    authorize()
    require(memory.scope(e, pid, False)[0] == pin, "changed index scope")
    if op.action == "evaluate":
        return await evaluate(e, pid, pin, rev, op, authorize)

    async def guard():
        await atlas.validate(e, pid, pin, rev)
        authorize()
        require(memory.scope(e, pid, False)[0] == pin, "changed index scope")

    if op.action == "plan":
        require(op.proposal and op.cases, "plan required")
        proposal = index_proposals.get(e.db, pid, op.proposal)
        require(
            proposal
            and proposal["stage"] == "PROPOSED"
            and proposal["pin"] == binding(e, pid, pin, rev)
            and proposal["revision"] == rev,
            "not a draft",
        )
    if op.action in ("plan", "extend", "rebuild"):

        def prepare(proof):
            require(memory.scope(e, pid, False)[0] == pin, "changed index scope")
            if op.action == "plan":
                return index_proposals.edit(e, pid, pin, rev, op, proof)
            return begin(e, pid, pin, rev, op, proof)

        def check_coverage(proof):
            require(
                index_proposals.coverage(e.db, pid) == proof[2], "baseline advanced"
            )

        return await checked_write(
            e, planned_baseline, (pid,), guard, prepare, on_change=check_coverage
        )
    if op.action in ("activate", "rollback"):
        t = pinned(e, pid, pin, rev, op.epoch, op.id)
        require(
            t["state"] == ("ACTIVE" if op.action == "rollback" else "EVALUATED")
            and op.receipt
            and op.receipt == t["receipt"],
            "wrong version",
        )

        def apply(proof):
            require(memory.scope(e, pid, False)[0] == pin, "changed index scope")
            require(pinned(e, pid, pin, rev, op.epoch, op.id) == t, "trial changed")
            switch(e, pid, t, op, proof)

        return await checked_write(e, verified_trial, (pid, t), guard, apply)
    with immediate(e):
        if op.action in ("propose", "reject"):
            return index_proposals.edit(e, pid, pin, rev, op, None)
        t = pinned(e, pid, pin, rev, op.epoch, op.id)
        require(
            op.action == "retire"
            and (t["state"] != "ACTIVE" or op.receipt == t["receipt"]),
            "rollback copy locked",
        )
        drop(e.db, pid)
        bump(e.db, pid, alias(e.db, pid)[1])
        emit(e, pid, t, "INDEX_RETIRED")


def mount(app, e, auth, config):
    @app.post("/api/index/{pid}")
    async def change(pid: str, body: Control, r: Request):
        auth.check(r, True)
        config()
        settings = e.cfg.model_dump()

        def authorize():
            auth.check(r, True)
            config()
            require(e.cfg.model_dump() == settings, "configuration changed")

        try:
            await perform(e, pid, body, authorize)
            return {"ok": True}
        except atlas.ERRORS:
            raise HTTPException(409, "Unavailable or changed index") from None

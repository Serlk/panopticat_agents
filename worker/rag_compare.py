"""Owner-initiated, in-memory strategy replay over one immutable Atlas read transaction."""

import asyncio
import hashlib
import json
import math
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, closing, contextmanager
from types import SimpleNamespace
from typing import Annotated

from cryptography.exceptions import InvalidSignature
from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    atlas,
    briefing,
    local_order,
    memory,
    postings,
    rag_budget,
    rag_reports,
    rag_trial,
)
from . import embedding_profiles as ep
from . import index_versions as iv
from . import lab_metrics as metrics
from . import rag_abstention as abstain
from .policy import Strict, require

PROTOCOL = "atlas-paths-v5"
BUDGET = 2400
ARMS = ("current", "lexical", "vector", "hybrid", "rrf", "expand", "guarded")
PathLabel = Annotated[str, Field(min_length=1, max_length=512)]


class Question(Strict):
    query: str = Field(min_length=1, max_length=240)
    relevance: dict[PathLabel, metrics.Grade] = Field(max_length=12)
    no_answer: bool = False


class Sample(Strict):
    revision: str = Field(pattern="^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    epoch: int = Field(ge=0)
    k: int = Field(ge=1, le=10)
    context_budget: int | None = Field(default=None, ge=128, le=BUDGET)
    cases: list[Question] = Field(min_length=2, max_length=8)
    calibration: list[Annotated[str, Field(min_length=1, max_length=240)]] = Field(
        default_factory=list, max_length=abstain.MAX_CONTROLS
    )


class Comparison(Sample):
    trial: rag_trial.Request | None = None
    rerank_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    archive: bool = False
    confirmed: bool
    owner_judgments: bool
    provenance: metrics.Provenance | None = None


def labels(sample):
    return ep.digest([[c.model_dump() for c in sample.cases], sample.calibration])


@contextmanager
def snapshot(root):
    uri = (root / "state.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


def fingerprint(db, pid, pin, sample):
    """Include the actual bytes: incremental encoding can advance without an epoch bump."""
    view = SimpleNamespace(db=db)
    epoch, active = iv.alias(db, pid)
    require(
        epoch == sample.epoch
        and ep.compatible(view)
        and atlas.fresh(view, pid, pin, sample.revision),
        "stale snapshot",
    )
    require(
        not db.execute(
            "SELECT 1 FROM rag_files WHERE project=? AND state='pending' LIMIT 1",
            (pid,),
        ).fetchone(),
        "index parsing",
    )
    state = hashlib.sha256()
    paths = set()
    n = skipped = 0
    for row in db.execute(
        """SELECT u.rowid,u.path,u.seq,u.kind,u.line,u.last,u.symbol,u.refs,u.keywords,u.digest,f.oid,f.size,f.state,u.vector
      FROM rag_units u LEFT JOIN rag_files f USING(project,path)
      WHERE u.project=? ORDER BY u.path,u.seq LIMIT ?""",
        (pid, iv.MAX_UNITS + 1),
    ):
        n += 1
        require(n <= iv.MAX_UNITS and row[-2] == "ready", "invalid source")
        if row[-1] == b"":
            skipped += 1
        else:
            memory.unpack(row[-1])
        state.update(ep.digest(list(row[:-1])).encode())
        state.update(b"0" if row[-1] == b"" else b"1" + row[-1])
        paths.add(row["path"])
    require(n > skipped, "no encoded units")
    for case in sample.cases:
        require(
            case.relevance.keys() <= paths
            and (
                not case.relevance if case.no_answer else any(case.relevance.values())
            ),
            "unknown target",
        )
    return {
        "snapshot": ep.digest(
            [
                pid,
                atlas.fingerprint(pin),
                sample.revision,
                epoch,
                active,
                iv.space(),
                state.hexdigest(),
            ]
        ),
        "generation": active,
        "units": n,
        "encoded": n - skipped,
        "skipped": skipped,
        "files": len(paths),
        "fts": postings.available(db),
    }


def verify(root, pid, pin, sample):
    with snapshot(root) as db:
        return fingerprint(db, pid, pin, sample)


def ordered(hits, k):
    """Unpacked controls still use identical reference and byte caps."""
    out = []
    used = 2
    for row in hits:
        candidate = briefing.projection(row, "context")
        cost = len(briefing.encode(candidate).encode()) + bool(out)
        if used + cost <= BUDGET:
            out.append(candidate)
            used += cost
            if len(out) == k:
                break
    return out


def rank(db, pid, query, v, arm, k, *, return_hits=False):
    view = SimpleNamespace(db=db)
    rows = []
    if arm != "vector":
        rows = briefing.stored(
            view,
            pid,
            atlas.keywords(query) - briefing.NOISE,
            action="context",
            key=query.strip(),
        )
    capped = len(rows) == briefing.MAX_CANDIDATES
    if arm == "lexical":
        return ordered(briefing.rank(rows, query), k), capped
    if arm == "rrf":
        lexical = briefing.rank([dict(r) for r in rows], query)
        ranks = {r["unit"]: 1 / (60 + i) for i, r in enumerate(lexical, 1)}
    ids = briefing.nearest_ids(
        db, pid, v, threshold=-2 if arm in {"vector", "rrf"} else 0.48
    )
    extra = set(ids) - {row["unit"] for row in rows}
    if extra:
        rows.extend(briefing.stored(view, pid, ids=extra))
    if arm == "vector":
        by_id = {row["unit"]: row for row in rows}
        return ordered((by_id[i] for i in ids), k), False
    if arm == "rrf":
        for i, key in enumerate(ids, 1):
            ranks[key] = ranks.get(key, 0) + 1 / (60 + i)
        # Production lexical features feed pack; admission uses both independent lists.
        briefing.rank(rows, query)
        hits = [r for r in rows if r["unit"] in ranks]
        for r in hits:
            r["score"] = 3 * int(r.get("literal", False)) + 61 * ranks[r["unit"]]
        hits.sort(key=lambda r: (-r["score"], r["path"], r["line"]))
    else:
        for row in rows:
            if row["vector"]:
                row["cosine"] = math.sumprod(v, memory.unpack(row["vector"]))
        hits = briefing.rank(rows, query)
        if arm == "hybrid":
            return ordered(hits, k), capped
    selected = [] if arm == "guarded" else None
    entries = briefing.pack(hits, k, BUDGET, selected=selected)
    if return_hits:
        require(arm == "current", "expected baseline")
        return entries, capped, hits
    if selected and briefing.evidence(query, selected)["weak_overlap"]:
        return [], capped
    if arm == "expand" and not entries:
        # Shadow only: a nearest neighbour is a suggestion, not verified evidence.
        nearest = briefing.nearest_ids(db, pid, v, threshold=0.0)[:2]
        if nearest:
            candidates = briefing.stored(view, pid, ids=nearest)
            scored = sorted(
                ((math.sumprod(v, memory.unpack(r["vector"])), r) for r in candidates),
                key=lambda pair: -pair[0],
            )
            if scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                entries = ordered([scored[0][1]], 1)
    return entries, capped


def capture(root, pid, pin, sample, vectors, expected, stop):
    split = len(sample.cases)
    require(len(vectors) == split + len(sample.calibration), "incomplete batch")
    names = ARMS + ("calibrated",) if sample.calibration else ARMS
    runs = {arm: [] for arm in names}
    replay = (
        rag_budget.Replay(sample.context_budget, sample.k)
        if sample.context_budget is not None
        else None
    )
    if replay:
        runs["budget"] = []
    capped = 0
    # Short opaque labels carry no file names beyond this transaction.
    with snapshot(root) as db:
        require(fingerprint(db, pid, pin, sample) == expected, "changed snapshot")
        if sample.calibration:
            before = time.perf_counter()
            negatives = [memory.unpack(blob) for blob in vectors[split:]]
            distribution = [
                score for score, _ in abstain.strongest(db, pid, negatives, stop)
            ]
            score_ms = (time.perf_counter() - before) * 1000
        for idx, (case, blob) in enumerate(
            zip(sample.cases, vectors[:split], strict=True)
        ):
            v = memory.unpack(blob)
            # Rotate order to avoid always giving one strategy a warm page cache.
            offset = idx % len(names)
            for arm in names[offset:] + names[:offset]:
                require(not stop.is_set(), "comparison cancelled")
                start = time.perf_counter_ns()
                cpu = time.thread_time_ns()
                args = (db, pid, case.query, v, arm, sample.k)
                if replay and arm == "current":
                    entries, limited, hits = rank(*args, return_hits=True)
                else:
                    entries, limited = rank(*args)
                if arm == "calibrated" and not entries:
                    entries = abstain.rescue(db, pid, v, distribution, stop)
                    if len(briefing.encode(entries).encode()) > BUDGET:
                        entries = []
                size = len(briefing.encode(entries).encode())
                cpu_ms = (time.thread_time_ns() - cpu) / 1e6
                ms = (time.perf_counter_ns() - start) / 1e6
                if arm == "current":
                    capped += int(limited)
                    if replay:
                        require(not stop.is_set(), "comparison cancelled")
                        runs["budget"].append(replay.measure(case, hits, entries))
                        del hits
                # Keep each occupied reference slot. Only the first occurrence earns credit.
                ids = [memory.sha(row["path"])[:48] for row in entries]
                runs[arm].append(
                    metrics.Ranking(
                        ids=ids, context_bytes=size, latency_ms=ms, cpu_ms=cpu_ms
                    )
                )
    recipe = {
        "protocol": PROTOCOL,
        "k": sample.k,
        "bytes": BUDGET,
        "space": iv.space(),
        "limit": briefing.MAX_CANDIDATES,
        "fts": expected["fts"],
        "sqlite": sqlite3.sqlite_version,
    }

    def strategy(name):
        config = [recipe, name]
        if name == "budget":
            config += [rag_budget.METHOD, sample.context_budget]
        if name == "calibrated":
            config += [abstain.METHOD, abstain.DENOMINATOR, len(sample.calibration)]
        return metrics.Strategy(id=name, config_sha256=ep.digest(config))

    arms = {}
    for arm in list(runs)[1:]:
        cases = [
            metrics.EvaluationCase(
                id=str(i),
                relevance={memory.sha(path)[:48]: g for path, g in q.relevance.items()},
                baseline=runs["current"][i],
                candidate=runs[arm][i],
            )
            for i, q in enumerate(sample.cases)
            if not q.no_answer
        ]
        pair = metrics.compare_rankings(
            cases, strategy("current"), strategy(arm), sample.k
        )
        arms["current"] = pair["baseline"]
        arms[arm] = pair["candidate"] | {"delta": pair["paired_delta"]}
    negatives = [i for i, q in enumerate(sample.cases) if q.no_answer]
    positives = [i for i, q in enumerate(sample.cases) if not q.no_answer]
    for name, stats in arms.items():
        by_query = runs[name]
        false_hits = sum(bool(by_query[i].ids) for i in negatives)
        missed = sum(
            not any(
                memory.sha(path)[:48] in by_query[i].ids
                for path, grade in sample.cases[i].relevance.items()
                if grade > 0
            )
            for i in positives
        )
        stats["missed_queries"] = missed
        stats["miss_rate"] = missed / len(positives)
        stats["false_hits"] = false_hits
        stats["false_hit_rate"] = false_hits / len(negatives) if negatives else None
        stats["control_bytes"] = metrics.distribution(
            [by_query[i].context_bytes for i in negatives]
        )
    results = ep.digest({key: [r.ids for r in run] for key, run in runs.items()})
    return {
        **recipe,
        **expected,
        "revision": sample.revision,
        "epoch": sample.epoch,
        "cases": len(sample.cases),
        "positives": len(positives),
        "controls": len(negatives),
        "case_digest": labels(sample),
        "ranking_digest": results,
        "capped": capped,
        "guard": abstain.transitions(sample.cases, runs),
        "calibration": abstain.summary(
            sample.cases, runs, len(sample.calibration), score_ms
        )
        if sample.calibration
        else None,
        "arms": arms,
        **({"budget": replay.report()} if replay else {}),
    }


@asynccontextmanager
async def exclusive(e):
    require(not getattr(e, "rag_comparing", False), "active comparison")
    e.rag_comparing = True
    try:
        async with asyncio.timeout(60):
            yield
    finally:
        e.rag_comparing = False


async def run(e, pid, sample, authorize):
    async with exclusive(e):
        return await compare(e, pid, sample, authorize)


def validate_queries(sample):
    require(
        len({c.query.strip().casefold() for c in sample.cases}) == len(sample.cases)
        and sum(not q.no_answer for q in sample.cases) >= 2
        and all(memory.safe(c.query) and c.query.strip() for c in sample.cases),
        "invalid queries",
    )
    abstain.independent(sample.cases, sample.calibration)


async def compare(e, pid, sample, authorize, *, registered=None):
    start = time.monotonic()
    authorize()
    validate_queries(sample)
    pin, _, _, _ = memory.scope(e, pid, False)

    async def guard():
        await memory.pre_dispatch(e, pid, pin, sample.revision, False)
        authorize()
        iv.binding(e, pid, pin, sample.revision)
        require(
            atlas.epoch(e, pid) == sample.epoch and local_order.present(), "unavailable"
        )

    await guard()
    expected = await memory.bounded_read(verify, e.root, pid, pin, sample)
    await guard()
    if registered is not None:
        require(
            expected["snapshot"] == registered["snapshot"]
            and expected["fts"] == registered["fts"],
            "registered snapshot changed",
        )
    t = time.monotonic()
    vectors = await memory.leased_embed(
        e,
        [
            {"task": "query", "text": q}
            for q in [c.query for c in sample.cases] + sample.calibration
        ],
        priority=2,
        guard=guard,
    )
    elapsed = time.monotonic() - t
    await guard()
    stop = threading.Event()
    work = asyncio.create_task(
        asyncio.to_thread(capture, e.root, pid, pin, sample, vectors, expected, stop)
    )
    try:
        report = await asyncio.shield(work)
    finally:
        stop.set()
        await asyncio.gather(work, return_exceptions=True)
    require(
        await memory.bounded_read(verify, e.root, pid, pin, sample) == expected,
        "changed snapshot",
    )
    await guard()
    return report | {
        "batch_ms": elapsed * 1000,
        "total_ms": (time.monotonic() - start) * 1000,
    }


def database_version(db):
    # Own writes change total_changes. Other connections change data_version.
    return db.total_changes, db.execute("PRAGMA data_version").fetchone()[0]


def mount(app, e, auth, config):
    rag_reports.mount(app, e, auth, config)

    @app.post("/api/index/{pid}/compare")
    async def replay(pid: str, r: Request):
        def authorize():
            auth.check(r, True)
            config()

        authorize()
        try:
            op = Comparison.model_validate(
                json.loads(await r.body(), object_pairs_hook=metrics.unique_keys)
            )
            require(
                op.confirmed and op.owner_judgments == (op.provenance is None),
                "evaluation attestation required",
            )
            source = op.provenance or metrics.Provenance(
                origin="user_provided",
                judgment="human",
                license="owner-evaluation",
                purpose="evaluation",
                rights_verified=op.owner_judgments,
                consent=op.confirmed,
                source_sha256=labels(op),
            )
            bound = rag_reports.binding(e, pid) if op.archive else None
            pin = memory.scope(e, pid, False)[0]

            async def measure():
                admission = None
                plan = active[0] if active else None
                if op.rerank_digest:
                    from . import rag_shadow

                    result, admission = await rag_shadow.compare(
                        e, pid, op, authorize, registered=plan
                    )
                else:
                    result = await compare(e, pid, op, authorize, registered=plan)
                if active:
                    require(
                        await memory.bounded_read(rag_trial.methodology)
                        == active[0]["methodology"],
                        "trial methodology changed",
                    )
                    rag_trial.attach(active, result)
                if not bound:
                    return result, None, None, admission
                obj = await rag_reports.prepare(
                    e,
                    pid,
                    bound,
                    result,
                    source,
                    registration=active[0]["id"] if active else None,
                )
                # The alias epoch alone does not detect every change to stored vectors.
                for _ in range(2):
                    sequence = database_version(e.db)
                    after = await memory.bounded_read(verify, e.root, pid, pin, op)
                    observed = after["snapshot"]
                    if admission:
                        cache_hash, _ = await memory.bounded_read(
                            rag_shadow.memory_snapshot, e.root, pid
                        )
                        observed = rag_shadow.source(observed, cache_hash)
                        await memory.bounded_read(
                            rag_shadow.verify_model, e.cfg, pid, admission
                        )
                    require(
                        observed == result["snapshot"]
                        and after["fts"] == result["fts"],
                        "snapshot changed",
                    )
                    await memory.pre_dispatch(e, pid, pin, op.revision, False)
                    if sequence == database_version(e.db):
                        return result, obj, sequence, admission
                raise ValueError("busy database")

            async with exclusive(e), rag_trial.session(e, pid, op, pin) as active:
                if op.trial:
                    receipt = await rag_trial.declare(
                        e, pid, op, source, bound, pin, authorize, active
                    )
                    if not active:
                        return {
                            "revision": op.revision,
                            "epoch": op.epoch,
                            "trial": receipt,
                        }
                task = asyncio.create_task(measure())
                try:
                    while True:
                        done, _ = await asyncio.wait([task], timeout=0.25)
                        if await r.is_disconnected():
                            raise HTTPException(409, "Disconnected")
                        if done:
                            break
                    result, obj, sequence, admission = task.result()
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    elif not task.cancelled():
                        task.exception()
                authorize()
                iv.binding(e, pid, pin, op.revision)
                require(
                    memory.scope(e, pid, False)[0] == pin
                    and atlas.epoch(e, pid) == op.epoch,
                    "index changed",
                )
                with e.transaction():
                    if op.rerank_digest and active:
                        from . import rag_shadow

                        rag_shadow.check_admission(e, pid, active[0]["pilot"])
                    elif op.rerank_digest:
                        from . import lab_release

                        require(
                            lab_release.evidence(e, pid, "rerank") == admission,
                            "model changed",
                        )
                    if obj:
                        require(
                            sequence == database_version(e.db), "changed during commit"
                        )
                        result["archive"] = rag_reports.register(e, pid, bound, obj)
                        if active:
                            rag_trial.finish(e, pid, op.trial, active, obj)
                    e.emit(
                        "MODEL_EVALUATION_COMPLETED",
                        project=pid,
                        source="semantic",
                        payload={
                            "protocol": result["protocol"],
                            "cases": result["cases"],
                            "k": op.k,
                            "units": result["units"],
                        },
                    )
                active.clear()
                return result | {"provenance": source.model_dump()}
        except (*atlas.ERRORS, RecursionError, InvalidSignature):
            raise HTTPException(
                409, "Unavailable or changed comparison inputs"
            ) from None

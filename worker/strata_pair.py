"""Owner-confirmed, paired evaluation of grounded Strata answers. Never a worker tool."""

import asyncio
import json
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Annotated, Literal

from fastapi import HTTPException, Request
from pydantic import Field, model_validator

from . import (
    answer_evidence,
    lab_trials,
    memory,
    rag,
    rag_trial,
    strata,
    strata_access,
    strata_costs,
    strata_series,
    strata_trial,
    supervision,
    usage,
)
from . import lab_registry as reg
from .policy import Strict, require
from .runtime import Failure
from .store import bounded_writer

KIND = strata_costs.KIND
PROTOCOL = strata_series.PAIR


class Reference(Strict):
    path: strata_trial.Source
    line: int = Field(ge=1, le=1048576)


class Target(Strict):
    answers: list[Annotated[str, Field(min_length=1, max_length=420)]] = Field(
        max_length=5
    )
    required: list[Reference] = Field(max_length=3)
    no_answer: bool


class Pair(strata_trial.Question):
    protocol: Literal["grounded-pair-v1"]
    project: reg.ID
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    paths: list[strata_trial.Source] = Field(min_length=1, max_length=4)
    series: str = Field(pattern="^[0-9a-f]{32}$")
    position: int = Field(ge=0, lt=50)
    expected: Target
    confirmed: bool
    independent_rights: bool

    @model_validator(mode="after")
    def admitted(self):
        target = self.expected
        require(
            self.confirmed
            and self.independent_rights
            and self.query.strip()
            and memory.safe(self.query)
            and len(set(self.paths)) == len(self.paths)
            and target.no_answer == (not target.answers) == (not target.required)
            and all(a.strip() == a and memory.safe(a) for a in target.answers)
            and all(ref.path in self.paths for ref in target.required)
            and len({(ref.path, ref.line) for ref in target.required})
            == len(target.required),
            "invalid control",
        )
        return self


@dataclass
class Call:
    effort: str
    correction: bool
    counters: dict = field(default_factory=lambda: {"posts": 0})
    reply: bool = False

    def capture(self, raw):
        self.reply = bool(raw["strata_metrics"].replies) and not raw.get(
            "partial", False
        )
        self.counters = usage.tokens(raw)
        self.counters["reasoning_tokens"] = raw["strata_metrics"].counters()[
            "reasoning_tokens"
        ]
        self.counters["posts"] = raw["strata_metrics"].posts
        self.counters["budget_peak"] = raw["strata_metrics"].budget_peak


def matches(citation, ref):
    return (
        citation["path"] == ref.path
        and citation["line"] <= ref.line <= citation["end_line"]
    )


def grade(result, evidence, query, target):
    """Retry eligibility must not depend on the hidden expected answer or anchors."""
    if result.get("truncated"):
        return "LENGTH"
    content = result["answer"]
    try:
        parsed = rag.Reply.model_validate(strata.parse(content))
    except (Failure, ValueError):
        return "FORMAT"
    try:
        checked = rag.verified_answer(content, evidence, query)
    except (ValueError, Failure):
        return "EVIDENCE"
    if checked["status"] == "INSUFFICIENT":
        if parsed.answer or parsed.sources:
            return "EVIDENCE"
        return "CORRECT_REFUSAL" if target.no_answer else "REFUSED"
    citations = checked["citations"]
    if checked["text"] not in target.answers:
        return "VALUE_MISMATCH"
    if not all(
        any(matches(c, r) for c in citations) for r in target.required
    ) or not all(any(matches(c, r) for r in target.required) for c in citations):
        return "SOURCE_MISMATCH"
    return "EXACT"


def prepare(e, root, sample, query):
    counts = {}
    rows, _ = strata_trial.snapshot(e, sample, root, line_counts=counts)
    hits = strata_trial.select(rows, query, "linked_text")
    evidence = rag.excerpts(
        root, root.exclude, strata_trial.is_game(sample, root), sample.revision, hits
    )
    return answer_evidence.relevant(query, evidence), counts


def profile(e, *, in_flight=False):
    node = e.providers.adapters["strata"].node
    require(
        node
        and not node.blocked
        and (
            not node.admission(existing=True)
            or (
                in_flight
                and node.reason(existing=True) in {"", "BUSY"}
                and node.status["service"] == "active"
            )
        )
        and node.status["profile"] == "compact-32.json"
        and node.status["context"] == 32768
        and node.status["model"] == strata.MODEL,
        "node unavailable",
    )


async def acquire(e, op, ns, plan, verify, context, receipt):
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    tags = rag_trial.holdouts(salt, ns, SimpleNamespace(cases=[op], calibration=[]))
    async with bounded_writer(e, preflight=verify):
        require(
            set(tags).isdisjoint(getattr(e, "atlas_explored", ()))
            and not e.db.execute(
                "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=''", (ns,)
            ).fetchone(),
            "history conflict",
        )
        strata_series.compatible(e, salt, ns, op, plan, context, receipt)
        # A registered series owns the question, but every individual attempt
        # still needs a fresh single-use reservation, including after a restore.
        if receipt is None:
            lab_trials.claim(e, ns, tags, plan["id"], exclusive=True)
        lab_trials.claim(e, ns, ["strata1:" + plan["id"]], plan["id"], exclusive=True)
        blob = reg.put(e.root, ns, reg.encode(plan))
        item = {"id": plan["id"], "digest": blob, "status": "READY", "version": 1}
        item = strata_costs.initialize(salt, ns, item)
        reg.register(e, op.project, ns, KIND, item)
        return lab_trials.transition(e, op.project, ns, KIND, item, "STARTED")


async def evaluate(e, op, authorize, connected, *, draft=None, manifest=None):
    def authorized():
        authorize()
        require(e.cfg.strata.model == strata.MODEL, "compact-32 protocol only")

    authorized()
    pid = op.project
    # The retrieval side receives neither the answer, reference lines nor case id.
    sample = SimpleNamespace(project=pid, revision=op.revision, paths=op.paths)
    ns = reg.scope(e, pid)
    initial = strata_trial.binding(e, sample)
    root = initial[0]
    settings = e.cfg.model_dump()
    key = strata_series.case_key(op.series, op.position)
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]

    def current():
        authorized()
        require(
            connected()
            and settings == e.cfg.model_dump()
            and strata_trial.binding(e, sample) == initial
            and reg.scope(e, pid) == ns,
            "scope changed",
        )
        return True

    async def verify():
        current()
        require(
            (await memory.bounded_read(strata_access.revision, root))[0] == op.revision,
            "revision changed",
        )
        current()

    def valid():
        try:
            profile(e, in_flight=True)
            return current()
        except (HTTPException, ValueError, RuntimeError, OSError, KeyError):
            return False

    async def before_send():
        try:
            await verify()
            profile(e)
        except (HTTPException, ValueError, RuntimeError, OSError, KeyError):
            raise Failure("mode_blocked") from None

    await verify()
    evidence, counts = await memory.bounded_read(prepare, e, root, sample, op.query)
    require(
        all(ref.line <= counts[ref.path] for ref in op.expected.required),
        "reference outside file",
    )
    await verify()
    payload = rag.payload_for(op.query, evidence)
    version = await memory.bounded_read(rag_trial.methodology)
    binding = rag_trial.tag(
        salt,
        ns,
        PROTOCOL,
        [op.model_dump(), initial[1:], root.pin, root.exclude, payload, version],
    )
    plan = {"id": key, "scope": ns, "protocol": PROTOCOL, "binding": binding}

    context = strata_series.cohort(e, salt, ns, op, initial, version)
    await verify()
    if draft is not None:
        # Atlas records exploration on exit. Do not reserve questions between
        # its initial check and the publication of those exposure tags.
        with e.lock("atlas-trial"):
            return await strata_series.prepare(
                e, salt, ns, op, plan, context, draft, verify
            )
    strata_series.compatible(e, salt, ns, op, plan, context, manifest)

    def receipt(result):
        return rag_trial.tag(salt, ns, "strata-result", [binding, result])

    saved, obj = lab_trials.load(e, ns, key, KIND, PROTOCOL, 4096, body_limit=16384)
    if saved is not None:
        require(saved == plan and obj["status"] == "RECORDED", "case consumed")
        previous = obj["result"]["metrics"]
        require(receipt(previous) == obj["result"]["receipt"], "invalid result")
        return previous | {"cached": True}

    async def ready():
        current()
        adapter = e.providers.adapters["strata"]
        require(adapter.node is not None, "missing node")
        await adapter.node.poll(True)
        profile(e)
        current()
        # The monitor may have seen our previous request busy. A transition back
        # to idle invalidates the probe. Recheck via GET, preserving auth backoff.
        if (
            adapter.probe(e.cfg) == "UNKNOWN"
            and adapter.health != "AUTH_REQUIRED"
            and e.providers.pool(adapter)["state"] == "CLOSED"
        ):
            await strata.reconcile(e, adapter)
        else:
            await strata.refresh(e)
        profile(e)
        require(supervision.local_state(e, pid) == "AVAILABLE", "provider busy")
        await verify()

    active = None

    async def begin():
        nonlocal active
        with e.lock("atlas-trial"):
            active = await acquire(e, op, ns, plan, verify, context, manifest)

    if not evidence:
        # A retrieval miss is evaluated without contacting a model.
        await begin()
    order = ["none", "high"] if op.position % 2 == 0 else ["high", "none"]
    result = {
        "order": order,
        "sources": len(evidence),
        "arms": {},
        "status": {},
        "retrieval": "EVIDENCE"
        if evidence
        else "NO_EVIDENCE_CONTROL"
        if op.expected.no_answer
        else "RETRIEVAL_MISS",
    }
    try:
        for effort in order if evidence else []:
            calls = []
            result["arms"][effort] = calls
            for correction in (False, True):
                await ready()
                call = Call(effort, correction)
                start = None

                async def admitted(call=call):
                    nonlocal active, start
                    if active is None:
                        await begin()
                    active = await strata_costs.checkpoint(
                        e, ns, salt, active, call, verify=verify
                    )
                    start = time.monotonic_ns()

                try:
                    reply = await strata.consult(
                        e,
                        pid,
                        payload,
                        valid,
                        verify_revision=before_send,
                        trial=call,
                        on_admitted=admitted,
                    )
                finally:
                    if start is not None:
                        elapsed = round((time.monotonic_ns() - start) / 1e6, 3)
                        # Preserve observed spend even if the caller or grant has gone.
                        active = await strata_costs.checkpoint(
                            e, ns, salt, active, call, elapsed=elapsed
                        )
                await verify()
                require(
                    start is not None
                    and reply.get("status") == "ok"
                    and reply.get("model") == strata.MODEL,
                    "incomplete pair",
                )
                outcome = grade(reply, evidence, op.query, op.expected)
                calls.append({"outcome": outcome, "ms": elapsed, **call.counters})
                if outcome not in ("FORMAT", "EVIDENCE"):
                    break
            result["status"][effort] = (
                "verified"
                if outcome == "EXACT"
                else "mismatch"
                if outcome in {"VALUE_MISMATCH", "SOURCE_MISMATCH"}
                else "insufficient_context"
            )
        require(
            version == await memory.bounded_read(rag_trial.methodology),
            "implementation changed",
        )
        async with bounded_writer(e, preflight=verify):
            current()
            lab_trials.transition(
                e,
                pid,
                ns,
                KIND,
                active,
                "RECORDED",
                {"metrics": result, "receipt": receipt(result)},
            )
        return result | {"cached": False}
    except BaseException:
        # No admission means no single-use case was consumed. Once begun,
        # even a failed write leaves STARTED, never permission to resubmit.
        if active is None:
            raise
        async with bounded_writer(e):
            lab_trials.transition(e, pid, ns, KIND, active, "INTERRUPTED")
        raise


def mount(app, e, auth, config):
    @app.get("/api/lab/{pid}/strata-summary/{key}")
    async def report(pid: str, key: str, r: Request):
        if auth.check(r)["role"] != "control":
            raise HTTPException(403)
        try:
            config()
            e.assert_current()
            ns = reg.scope(e, pid)

            def read():
                from .store import Store

                view = Store(e.cfg, read_only=True)
                try:
                    view.db.execute("BEGIN")
                    result = strata_series.report(view, ns, key)
                    view.assert_current()
                    return result
                finally:
                    view.db.close()

            result = await memory.bounded_read(read)
            config()
            e.assert_current()
            require(
                ns == reg.scope(e, pid) and auth.check(r)["role"] == "control",
                "scope changed",
            )
            return result
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - never disclose source or holdout details
            raise HTTPException(409, "Series unavailable") from None

    @app.post("/api/lab/{pid}/strata-prepare/{count}")
    async def register(pid: str, count: int, r: Request):
        session = auth.check(r, True)
        return await dispatch(
            pid, r, draft=(session, count, r.headers.get("x-strata-draft"))
        )

    @app.post("/api/lab/{pid}/strata-pair")
    async def run(pid: str, r: Request):
        auth.check(r, True)
        return await dispatch(pid, r, manifest=r.headers.get("x-strata-plan"))

    async def dispatch(pid, r, **options):
        alive = True

        def authorize():
            auth.check(r, True)
            config()

        try:
            data = json.loads(await r.body(), object_pairs_hook=reg.unique)
            op = Pair.model_validate(data)
            require(pid == op.project, "different project")
            with e.lock("strata-pair"):
                # The middleware wraps receive in a task group. A nonblocking
                # is_disconnected poll can cancel before reading the disconnect.
                async def watch():
                    nonlocal alive
                    try:
                        while (await r.receive())["type"] != "http.disconnect":
                            await asyncio.sleep(0)
                    finally:
                        alive = False

                watcher = asyncio.create_task(watch())
                task = asyncio.create_task(
                    evaluate(e, op, authorize, lambda: alive, **options)
                )
                try:
                    return await asyncio.shield(task)
                finally:
                    alive = False
                    watcher.cancel()
                    # Do not cancel an in-flight generation or release its lease.
                    await asyncio.shield(
                        asyncio.gather(watcher, task, return_exceptions=True)
                    )
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - input, source and model text are private
            raise HTTPException(409, "Pair unavailable or already consumed") from None

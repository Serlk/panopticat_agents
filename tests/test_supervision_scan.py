"""Selective active supervision on disposable projects, without model requests."""

import asyncio
import threading
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

from worker import center, store, trees
from worker import supervision as sv

from .supervision_scan_pilot import history
from .test_providers import Fake, configure
from .test_routing_history import add
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


def snapshot(e):
    with ExitStack() as stack:
        receipts, code, reads, pending = sv._scan(e.cfg, stack)
        return list(receipts), list(code), list(reads), pending


def enable(e):
    e.daemon = e.cfg.codex_supervision = True
    configure(e, Fake("codex"), Fake("kimi"))
    e.register(e.cwd, "demo")


async def source(e):
    enable(e)
    t = await submit(
        e, provider="kimi", kind="analyze", role="researcher", paths=["app.py"]
    )
    assert sv.eligibility(t) == "PENDING"
    return t


def code(e, i, **kw):
    base, branch = trees.pinned(e.project("demo"))
    return add(
        e,
        i,
        **(
            {
                "status": "REVIEW_PENDING",
                "kind": "task",
                "phase": "task",
                "authors": ["kimi"],
                "base_revision": base,
                "branch": branch,
                "result_revision": "a" * 64,
            }
            | kw
        ),
    )


@pytest.mark.parametrize("deferred", [False, True])
def test_priority_late_candidates_and_exact_requests(e, deferred):
    enable(e)
    if deferred:
        e.db.execute("DROP INDEX jobs_supervision")
    older = code(e, 1)
    newer = code(e, 2)
    with (
        patch.object(
            trees, "pinned", return_value=(newer["base_revision"], newer["branch"])
        ),
        e.transaction(),
    ):
        for i in range(3, 405):
            t = code(e, i)
            req = sv._request_id(sv._link(t, False, None))
            e.db.execute(
                "INSERT INTO dispatch_requests VALUES (?,?,?,?)",
                ("demo", req, str(i), "existing"),
            )
        for i in range(405, 540):
            code(e, i, history_policy="withdrawn")
        code(e, 541, local_only=True)
        code(e, 542, cleaned=True)
        add(
            e,
            543,
            kind="research",
            phase="research",
            base_hash="a",
            result_revision="a",
            base_revision="rev",
            branch="main",
            paths=["app.py"],
            attempts=[{"provider": "kimi", "failed": False, "end": 10}],
            summary="done",
        )
    with (
        patch.object(e, "all", side_effect=AssertionError),
        spilled(),
        patch.object(e, "submit") as send,
    ):
        work = snapshot(e)
        assert len(work[1]) == 137 and len(work[2]) == 1
        assert [x[0] for x in work[1][-2:]] == [newer["task_id"], older["task_id"]]
        sv.tick(e)
    send.assert_called_once()
    assert send.call_args.kwargs["advisory"]["source"] == newer["task_id"]


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING", "WAITING_FOR_PROVIDER"])
def test_foreign_advisory_blocks(e, status):
    enable(e)
    code(e, 1)
    add(e, 2, project="other", status=status, advisory={"source": "unknown"})
    with patch.object(e, "submit") as send:
        sv.tick(e)
        send.assert_not_called()
        add(e, 2, project="other", status="CANCELLED", advisory={"source": "unknown"})
        sv.tick(e)
        send.assert_called_once()


def test_global_slots_and_waiting_indicator(e):
    enable(e)
    e.providers.save("provider/codex", limit=1)
    code(e, 1, local_only=True)
    add(e, 2, project="other", status="RUNNING", owner="codex")
    sv.tick(e)
    assert e.supervision_state == "waiting"
    code(e, 3)
    with patch.object(e, "submit") as send:
        sv.tick(e)
        send.assert_not_called()
        add(e, 2, project="other", status="FAILED")
        for i in range(e.cfg.max_parallel_tasks):
            add(e, 10 + i, project="other", status="RUNNING")
        sv.tick(e)
        assert e.supervision_state == "waiting"
        send.assert_not_called()


def test_mixed_history_query_plan_and_sql_budget(e):
    enable(e)
    with e.transaction():
        e.db.executemany("INSERT INTO jobs VALUES (?,?,?)", history(6000, 512))
    plan = [x[3] for x in e.db.execute("EXPLAIN QUERY PLAN " + store.SUPERVISION_ROWS)]
    assert any("jobs_supervision" in x for x in plan), plan
    e.db.set_progress_handler(lambda: 1, 5000)
    try:
        assert len(e.db.execute(store.SUPERVISION_ROWS).fetchall()) == 24
        assert len(e.supervision_load()) == 1
    finally:
        e.db.set_progress_handler(None, 0)
    assert snapshot(e) == ([], [], [], True)


def test_partial_upgrade_and_malformed_rows_fail_before_effects(e):
    enable(e)
    code(e, 1)
    e.db.execute("DROP INDEX jobs_supervision")
    assert e.routing_index_status() == "DEFERRED"
    e.build_routing_indexes()
    assert e.routing_index_status() == "READY"
    with patch.object(e, "submit") as send:
        for raw in (
            "{",
            "null",
            '{"status":"FAILED"}\x00',
            '{"status":null}',
            '{"status":"REVIEW_PENDING","project":"other","task_id":"bad"}',
        ):
            e.db.execute("INSERT OR REPLACE INTO jobs VALUES ('bad','demo',?)", (raw,))
            with pytest.raises(ValueError):
                sv.tick(e)
        send.assert_not_called()


@run
async def test_worker_scan_rechecks_late_hold_pause_revision_and_grant(e):
    t = await source(e)
    with patch.object(e, "submit") as send:
        for event in ("hold", "paused", "revision", "grant"):
            work = snapshot(e)
            assert len(work[2]) == 1
            if event == "hold":
                add(
                    e,
                    77,
                    project="other",
                    status="WAITING_FOR_PROVIDER",
                    advisory={"source": "other"},
                )
            elif event == "paused":
                center.perform(e, center.Action(action="paused", value=True))
            elif event == "revision":
                e.db.execute(
                    "UPDATE jobs SET body=json_set(body,'$.summary','new') WHERE id=?",
                    (t["task_id"],),
                )
            else:
                e.cfg.allowed_projects["demo"].exclude.append("private/*")
            list(sv._apply(e, work))
            send.assert_not_called()
            if event == "hold":
                add(e, 77, status="CANCELLED")
            if event == "paused":
                center.perform(e, center.Action(action="paused", value=False))
    assert not e.providers.adapters["codex"].calls


@run
async def test_live_submission_catches_competing_review(e):
    t = await source(e)
    original = e._submission

    @contextmanager
    def changed(task_id):
        add(e, 55, project="other", status="QUEUED", advisory={"source": "other"})
        with original(task_id) as create:
            yield create

    with patch.object(e, "_submission", changed), patch.object(e, "start") as start:
        await sv.tick_async(e)
        start.assert_not_called()
    assert not e.db.execute("SELECT 1 FROM dispatch_requests").fetchone()
    assert not e.get(t["task_id"]).get("approval")
    assert not e.providers.adapters["codex"].calls


@run
async def test_completed_receipt_after_idempotent_request_and_pending_advisory(e):
    t = await source(e)

    async def inspect(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_file", "path": "app.py"})
        return "s", {"summary": "ISSUES app.py subtracts the two inputs."}, 100

    c = e.providers.adapters["codex"]
    c.action = inspect
    await sv.tick_async(e)
    review = e.all()[0]
    await e.live[review["task_id"]]
    with e.transaction():
        for i in range(400):
            add(e, i, kind="task", status="APPLIED")
        add(
            e,
            500,
            project="other",
            status="WAITING_FOR_PROVIDER",
            advisory={"source": "unknown"},
        )
    receipts, _, reads, _ = snapshot(e)
    assert len(receipts) == 1 and not reads
    with (
        spilled(),
        patch.object(e, "all", side_effect=AssertionError),
        patch.object(sv, "_request_id", side_effect=AssertionError),
    ):
        # A busy worker still requires a structurally valid snapshot before
        # recording the first receipt. This row lacks the result identity.
        add(
            e,
            501,
            status="REVIEW_PENDING",
            kind="task",
            phase="task",
            authors=["kimi"],
            base_revision="base",
            branch="main",
        )
        with pytest.raises(KeyError, match="result_revision"):
            await sv.tick_async(e)
        assert not sv.rating(e.get(t["task_id"]))
        code(e, 501)
        await sv.tick_async(e)
        await sv.tick_async(e)
    current = e.get(t["task_id"])
    assert sv.rating(current) == -1 and not current.get("approval")
    assert len(c.calls) == 1 and not snapshot(e)[0]


@run
async def test_monitor_heartbeat_and_cancel_drain(e):
    enable(e)
    started = threading.Event()
    drained = threading.Event()
    heartbeat = asyncio.Event()

    async def workers():
        while not started.is_set():
            await asyncio.sleep(0.005)
        heartbeat.set()
        await asyncio.Event().wait()

    def blocked(cfg, stack, stop, limited):
        started.set()
        assert stop.wait(5)
        drained.set()
        return [], [], [], False

    with (
        patch.object(sv, "_scan", side_effect=blocked),
        patch.object(e, "_monitor_workers", side_effect=workers),
        patch.object(e, "submit") as send,
    ):
        monitor = asyncio.create_task(e.monitor())
        try:
            await asyncio.wait_for(heartbeat.wait(), 2)
        finally:
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
        assert drained.is_set()
        send.assert_not_called()


@run
async def test_real_collect_during_scan_keeps_snapshot_and_stops_rewriting(e):
    from worker.server import build

    t = await source(e)
    ident = t["task_id"]
    m = build(e)
    work = snapshot(e)
    assert len(work[2]) == 1

    def saved():
        return tuple(
            e.db.execute("SELECT rowid,body FROM jobs WHERE id=?", (ident,)).fetchone()
        )

    before = saved()
    for attempt in range(3):
        data = (await m.call_tool("kimi_collect", {"task_ids": [ident]}))[1]["result"]
        assert len(data) == 1
        if not attempt:
            after = saved()
            assert before != after and e.get(ident)["collected"]
        else:
            assert after == saved()
    with patch.object(e, "start") as start:
        sv._advance(e, sv._apply(e, work))
        assert start.call_count == 1 and e.all()[0]["advisory"]["source"] == ident
        await sv.tick_async(e)
        assert start.call_count == 1


@run
async def test_occupied_writer_defers_queue_and_rating_without_busy_wait(e):
    import time
    from contextlib import closing

    t = await source(e)

    async def inspect(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_file", "path": "app.py"})
        return "s", {"summary": "ISSUES app.py subtracts the two inputs."}, 100

    c = e.providers.adapters["codex"]
    c.action = inspect
    writer = store.Store(e.cfg, existing=True)

    async def defer():
        with writer.transaction():
            start = time.monotonic()
            await sv.tick_async(e)
            assert time.monotonic() - start < 1.5
            assert e.supervision_state == "waiting"
            assert (
                not e.db.in_transaction
                and e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
            )
            assert not sv.rating(e.get(t["task_id"]))

    with closing(writer.db):
        await defer()
        assert len(e.all()) == 1
        await sv.tick_async(e)
        review = e.all()[0]
        await e.live[review["task_id"]]
        await defer()
        await sv.tick_async(e)
        assert sv.rating(e.get(t["task_id"])) == -1 and len(c.calls) == 1


@run
async def test_pause_between_slices_leaves_no_timeout_or_transaction(e):
    enable(e)
    code(e, 1)
    code(e, 2)
    seen = []

    def slow_check(*args):
        import time

        time.sleep(0.015)
        seen.append(True)
        raise ValueError("defer")

    def pause():
        assert (
            not e.db.in_transaction
            and e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
        )
        center.perform(e, center.Action(action="paused", value=True))

    def attempt(*args):
        asyncio.get_running_loop().call_soon(pause)
        slow_check()

    with (
        patch.object(e.providers, "check_reviewer", side_effect=attempt),
        patch.object(e, "submit") as send,
    ):
        await sv.tick_async(e)
        assert seen == [True] and e.supervision_state == "paused"
        send.assert_not_called()


@contextmanager
def spilled():
    """Force even one handle to spill and verify lifetime on all exit paths."""
    streams = []
    original = sv.tempfile.SpooledTemporaryFile

    def track(**kw):
        stream = original(**kw)
        streams.append(stream)
        return stream

    with (
        patch.object(sv, "_HANDLE_BUFFER", 32),
        patch.object(sv.tempfile, "SpooledTemporaryFile", side_effect=track),
    ):
        try:
            yield streams
        finally:
            assert streams and all(x.closed for x in streams)


def test_spill_contains_only_identities_and_digest_in_private_unlinked_files(e):
    import json
    import os
    import stat

    enable(e)
    marker = "private-summary"
    t = code(e, 1, summary=marker)
    add(
        e,
        2,
        kind="research",
        phase="research",
        base_hash="rev",
        result_revision="rev",
        base_revision="rev",
        branch="main",
        paths=["app.py"],
        summary=marker,
        attempts=[{"provider": "kimi", "end": 10, "failed": False}],
    )

    with spilled() as streams, ExitStack() as stack:
        receipts, tasks, analyses, _ = sv._scan(e.cfg, stack)
        assert not list(receipts)
        for group, stream, ident in zip(
            (tasks, analyses), streams[1:], (t["task_id"], f"{2:032x}"), strict=True
        ):
            assert stream.name is not None
            statbuf = os.fstat(stream.fileno())
            assert statbuf.st_nlink == 0 and stat.S_IMODE(statbuf.st_mode) == 0o600
            assert statbuf.st_dev == e.root.stat().st_dev
            raw = stream.read()
            assert marker.encode() not in raw
            stream.seek(0)
            expected = [ident, "demo", sv._version(e.get(ident))]
            assert json.loads(raw) == expected
            assert list(group) == [expected]


@pytest.mark.parametrize("reason", ["late-invalid", "reserve", "flush"])
def test_failed_spill_makes_no_decisions(e, reason):
    import errno
    from types import SimpleNamespace

    enable(e)
    if reason == "late-invalid":
        # A valid status evades the active-work query. The full scan must
        # detect the foreign binding even after newer rows have spilled.
        e.db.execute(
            "INSERT INTO jobs VALUES ('bad','demo',"
            "json_object('status','REVIEW_PENDING','task_id','bad','project','other'))"
        )
    code(e, 1)
    code(e, 2)
    original = sv._Handles.finish

    def fail_last(self):
        if self.stream is streams[-1] and reason == "flush":
            raise OSError(errno.ENOSPC, "full")
        return original(self)

    with (
        spilled() as streams,
        patch.object(e, "submit") as send,
        patch.object(sv, "reconcile") as rate,
        patch.object(sv._Handles, "finish", fail_last),
        patch.object(
            store.shutil,
            "disk_usage",
            return_value=SimpleNamespace(
                free=store._FREE_RESERVE if reason == "reserve" else 10**10
            ),
        ),
    ):
        with pytest.raises(OSError if reason == "flush" else ValueError):
            sv.tick(e)
        if reason != "reserve":
            assert streams[1].name is not None
        send.assert_not_called()
        rate.assert_not_called()
        assert not e.db.in_transaction


@run
async def test_busy_slot_reopens_once_before_effects(e):
    from worker import monitor_history

    enable(e)
    t = code(e, 1)
    add(e, 2, project="other", status="RUNNING", advisory={"source": "unknown"})
    modes = []
    original = monitor_history.offload

    async def reopen(fn, cfg, stack, stop, limited, **kw):
        modes.append(limited)
        result = await original(fn, cfg, stack, stop, limited, **kw)
        if limited:
            assert not list(result[1])
            add(e, 2, project="other", status="CANCELLED")
        return result

    with (
        patch.object(monitor_history, "offload", side_effect=reopen),
        patch.object(e, "submit") as send,
        spilled() as streams,
    ):
        await sv.tick_async(e)
        assert modes == [True, False]
        assert len(streams) == 6 and all(x.closed for x in streams)
        send.assert_called_once()
        assert send.call_args.kwargs["advisory"]["source"] == t["task_id"]


@run
async def test_spilled_cancel_drains_before_close(e):
    enable(e)
    code(e, 1)
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    drained = threading.Event()
    original = sv._scan

    def block_after_scan(cfg, stack, stop, limited):
        result = original(cfg, stack, stop, limited)
        loop.call_soon_threadsafe(ready.set)
        assert stop.wait(5)
        assert streams[1].name is not None and not streams[1].closed
        drained.set()
        return result

    with (
        spilled() as streams,
        patch.object(sv, "_scan", side_effect=block_after_scan),
        patch.object(e, "submit") as send,
    ):
        task = asyncio.create_task(sv.tick_async(e))
        await asyncio.wait_for(ready.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert drained.is_set()
        send.assert_not_called()


@run
async def test_monitor_recovers_read_only_allocation_failure(e):
    from worker import rag_advisor

    enable(e)
    source = code(e, 1)
    original = sv._Handles.finish
    failed = threading.Event()
    restarted = asyncio.Event()
    states = []

    def fail_once(group):
        if not failed.is_set():
            failed.set()
            raise MemoryError("isolated read simulation")
        return original(group)

    def send(*args, **kwargs):
        assert kwargs["advisory"]["source"] == source["task_id"]
        assert failed.is_set() and all(stream.closed for stream in streams[:3])
        restarted.set()

    async def workers():
        while not restarted.is_set():
            states.append(getattr(e, "supervision_state", None))
            await asyncio.sleep(0.002)
        await asyncio.Event().wait()

    with (
        spilled() as streams,
        patch.object(sv, "PERIOD", 0.05),
        patch.object(sv._Handles, "finish", fail_once),
        patch.object(e, "submit", side_effect=send) as submit_review,
        patch.object(e, "_monitor_workers", side_effect=workers),
        patch.object(rag_advisor, "tick") as advisor,
    ):
        monitor = asyncio.create_task(e.monitor())
        success = asyncio.create_task(restarted.wait())
        try:
            done, _ = await asyncio.wait(
                [monitor, success], timeout=3, return_when=asyncio.FIRST_COMPLETED
            )
            if monitor in done:
                await monitor
            assert success in done
        finally:
            monitor.cancel()
            success.cancel()
            await asyncio.gather(monitor, success, return_exceptions=True)
        assert "error" in states and not e.db.in_transaction
        assert submit_review.called and advisor.called

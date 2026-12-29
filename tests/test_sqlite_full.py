"""Real SQLITE_FULL on a disposable WAL file. Never fill the host filesystem."""

import asyncio
import sqlite3
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from worker import center, delivery, providers, runtime, trees
from worker.engine import Engine

from .provider_contention import counts, queued
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


@contextmanager
def full(e, condition, *, workload_events=()):
    db = e.db
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    db.execute("CREATE TABLE pressure(data BLOB)")
    limit = db.execute("PRAGMA main.max_page_count").fetchone()[0]
    pages_now = db.execute("PRAGMA main.page_count").fetchone()[0]
    # Room for ordinary writes. Only the matching jobs insert exhausts it.
    free = db.execute("PRAGMA main.freelist_count").fetchone()[0]
    size = db.execute("PRAGMA main.page_size").fetchone()[0]
    pressure = (free + 65) * size
    assert pressure <= 8 * 1024 * 1024
    db.execute(f"PRAGMA main.max_page_count={pages_now + 64}")
    db.execute(f"""CREATE TEMP TRIGGER exhaust BEFORE INSERT ON main.jobs
        WHEN {condition}
        BEGIN INSERT INTO pressure VALUES(zeroblob({pressure})); END""")
    for event in workload_events:
        assert event in {"DELETE", "UPDATE"}
        db.execute(f"""CREATE TEMP TRIGGER exhaust_{event} BEFORE {event} ON main.lab_workloads
            BEGIN INSERT INTO pressure VALUES(zeroblob({pressure})); END""")
    try:
        yield pressure
    finally:
        assert not db.in_transaction
        for event in workload_events:
            db.execute(f"DROP TRIGGER exhaust_{event}")
        db.execute(f"PRAGMA main.max_page_count={limit}")
        db.execute("DROP TRIGGER exhaust")
        assert not db.execute("SELECT 1 FROM pressure").fetchone()
        db.execute("DROP TABLE pressure")
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def events(e, i, name):
    return e.db.execute(
        "SELECT count(*) FROM events WHERE task_id=? AND event_type=?", (i, name)
    ).fetchone()[0]


@run
async def test_full_at_reservation(e):
    i, a = queued(e, "kimi")
    before = counts(e, i, a)
    reserve = e._reserve
    errors = []

    def observe(*args):
        try:
            return reserve(*args)
        except sqlite3.Error as exc:
            errors.append(exc.sqlite_errorcode)
            raise

    with patch.object(e, "_reserve", observe):
        with full(e, "json_extract(NEW.body,'$.status')='RUNNING'"):
            e.start(i)
            scheduled = e.live[i]
            await asyncio.sleep(0)
            assert errors == [sqlite3.SQLITE_FULL]
            assert counts(e, i, a) == before
            assert (
                not e.reserved
                and not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
            )
        # No restart or second call to schedule. Resume on the ordinary wakeup.
        e.event.set()
        await scheduled
    assert e.get(i)["status"] == "COMPLETED" and len(a.calls) == 1


@run
async def test_full_at_environment_save_keeps_committed_dispatch_key(e):
    i, a = queued(e, "kimi")
    with full(
        e,
        """json_type(NEW.body,'$.attempts[#-1].execution_env') IS NOT NULL
                      OR json_extract(NEW.body,'$.status')<>'RUNNING'""",
    ):
        await e.schedule(i)
        assert e.unsent[i][0] == e._dispatch_key(e.get(i))
        assert not a.calls
    e._retire_unsent()
    assert not e.unsent and e.get(i)["status"] == "FAILED"
    assert delivery.mark(e.get(i)["attempts"][-1]) == "PREPARED"
    assert not a.calls and not e.providers.pool(a)["probe"]


@pytest.mark.parametrize("failure", ["terminal", "persistent", "restart", "cancel"])
def test_full_after_reply_never_replays(e, failure):
    async def scenario():
        active = False

        async def answer(*args):
            nonlocal active
            active = True
            return (
                "sid",
                {"summary": "done", "_usage": {"input_tokens": 43, "output_tokens": 5}},
                1,
            )

        a, b = Fake("codex", answer), Fake("kimi")
        configure(e, a, b)
        e.db.create_function("after_reply", 0, lambda: active)
        condition = "after_reply()"
        if failure == "terminal":
            condition += " AND json_extract(NEW.body,'$.status')='COMPLETED'"
        with full(e, condition):
            t = await submit(e, provider="codex", kind="research")
            i = t["task_id"]
            assert active and not e.db.in_transaction
            if failure != "terminal":
                assert i in e.unsent
                e._retire_unsent()
                assert i in e.unsent and e.get(i)["status"] == "RUNNING"
            else:
                assert t["status"] == providers.WAIT and not e.unsent
            assert not events(e, i, "TASK_COMPLETED")
        if failure == "cancel":
            e.signal(i, "cancel")
        if failure in ("persistent", "cancel"):
            e._retire_unsent()
            e._retire_unsent()
            assert not e.unsent
        if failure != "restart":
            assert events(e, i, "LAB_ADAPTER_REPLY") == 1
            assert e.get(i)["attempts"][-1]["transport_usage"]["input_tokens"] == 43
        peer = Engine(e.cfg, e.cwd)
        try:
            configure(peer, a, b)
            await peer.recover()
            peer.providers.tick()
            row = peer.get(i)
            if failure == "cancel":
                assert row["status"] == "CANCELLED"
            else:
                assert row["status"] == providers.WAIT and row["reason"] == "uncertain"
            assert (
                delivery.ambiguous(row)
                and delivery.mark(row["attempts"][-1]) == "UNKNOWN"
            )
            assert not row.get("approval") and not row.get("tested")
            if failure != "cancel":
                peer.cancel(i)
            with pytest.raises(ValueError, match="preserve partial work"):
                center.perform(peer, center.Action(action="retry", id=i))
            assert not peer.live and len(a.calls) == 1 and not b.calls
        finally:
            await peer.close()
            peer.db.close()

    asyncio.run(scenario())


@host
@run
async def test_full_at_approval(e):
    with patch.object(runtime, "invoke", fix):
        result = await submit(e)
        i, rev = result["task_id"], result["result_revision"]
        assert (await e.test(i))["exit"] == 0
        pages(e, i)
        before = e.get(i)
        with full(e, "json_extract(NEW.body,'$.status')='APPROVED'"):
            with pytest.raises(sqlite3.OperationalError) as fault:
                e.approve(i, rev, "subtraction corrected and tested")
            assert fault.value.sqlite_errorcode == sqlite3.SQLITE_FULL
            assert e.get(i) == before and not events(e, i, "REVIEW_APPROVED")
        with pytest.raises(ValueError):
            e.apply(i, rev)
        assert trees.head(e.cwd) == result["base_revision"]
        assert (
            e.approve(i, rev, "subtraction corrected and tested")["status"]
            == "APPROVED"
        )
        assert events(e, i, "REVIEW_APPROVED") == 1


@host
@run
async def test_cancel_between_full_and_settlement_preserves_unapproved_edit(e):
    attempt = e._attempt

    async def cancel_after_rollback(t, *args):
        try:
            await attempt(t, *args)
        except sqlite3.Error as exc:
            assert (
                exc.sqlite_errorcode == sqlite3.SQLITE_FULL and not e.db.in_transaction
            )
            e.signal(t["task_id"], "cancel")
            raise

    a, b = Fake("kimi", fix), Fake("codex")
    configure(e, a, b)
    with (
        patch.object(e, "_attempt", cancel_after_rollback),
        full(e, "json_extract(NEW.body,'$.status')='REVIEW_PENDING'"),
    ):
        t = await submit(e, provider="kimi")
    i, rev = t["task_id"], t["result_revision"]
    assert t["status"] == "CANCELLED" and delivery.ambiguous(t)
    assert delivery.mark(t["attempts"][-1]) == "UNKNOWN"
    assert rev != t["base_hash"] and t["changed"] == ["app.py"]
    assert e.data(t)[0] != e.data(t)[1] and t["authors"] == ["kimi"]
    assert not events(e, i, "REVIEW_REQUESTED") and not events(e, i, "TASK_COMPLETED")
    with pytest.raises(ValueError):
        e.approve(i, rev, "no review was performed")
    with pytest.raises(ValueError):
        e.apply(i, rev)
    assert "a-b" in (e.cwd / "app.py").read_text()
    assert len(a.calls) == 1 and not b.calls

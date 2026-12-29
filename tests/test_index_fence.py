"""Inject writes and cancellation between Atlas's read snapshot and its commit."""

import asyncio
import sqlite3
import threading
from contextlib import closing, contextmanager
from unittest.mock import patch

import pytest

from worker import atlas, local_order, memory
from worker import index_versions as iv
from worker.engine import Engine

from .test_index_proposals import pending, ready, view
from .test_index_versions import CASES, PID, control, encode, init, live
from .test_memory import vector
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@contextmanager
def encoder():
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode) as calls,
    ):
        yield calls


@contextmanager
def after_read(target, callback):
    read = memory.bounded_read
    seen = []

    async def raced(fn, *args):
        result = await read(fn, *args)
        if fn is target:
            seen.append(result)
            callback(len(seen))
        return result

    with patch.object(memory, "bounded_read", side_effect=raced):
        yield seen


def drift(db):
    db.execute(
        "UPDATE atlas_variant SET proposal=? WHERE path='test_app.py'", (vector(),)
    )


def unrelated(e):
    e.db.execute(
        "INSERT INTO heartbeat VALUES(0,0) ON CONFLICT(pid) DO UPDATE SET at=at+1"
    )


@host
@run
async def test_external_change_between_read_and_writer_blocks_activation(e):
    with (
        encoder(),
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):
        await ready(e)
        await control(e, "evaluate")
        old = live(e)
        state = iv.alias(e.db, PID)
        with (
            after_read(iv.verified_trial, lambda _: drift(other)) as seen,
            pytest.raises(ValueError, match="trial changed"),
        ):
            await control(e, "activate")
        assert len(seen) == 1
        assert state == iv.alias(e.db, PID) and live(e) == old
        assert view(e)["items"][0]["stage"] == "VALIDATED"
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='INDEX_SWITCHED'"
        ).fetchone()


@host
@run
async def test_same_size_change_fences_plan_and_begin(e):
    await init(e)
    await control(e, "propose", proposal=view(e)["token"])
    ident = view(e)["draft"]

    for action, blob in (("plan", vector(False)), ("extend", vector())):

        def change(n, replacement=blob):
            if n == 1:
                e.db.execute(
                    "UPDATE rag_units SET vector=? WHERE path='app.py'", (replacement,)
                )

        with (
            encoder(),
            after_read(iv.planned_baseline, change),
            pytest.raises(ValueError, match="baseline advanced"),
        ):
            await control(
                e, action, proposal=ident, cases=CASES if action == "plan" else []
            )
        assert not iv.trial(e.db, PID) and not e.db.in_transaction
        if action == "plan":
            assert view(e)["items"][0]["stage"] == "PROPOSED"
            await control(e, "plan", proposal=ident, cases=CASES)
    assert view(e)["items"][0]["stage"] == "EXPERIMENT_PENDING"


@host
@run
async def test_final_batch_digest_fanout_and_transient_busy(e):
    with encoder() as model:
        await init(e)
        e.db.execute("""INSERT INTO rag_units SELECT project,path,seq+20,kind,line,last,symbol,refs,keywords,digest,vector
          FROM rag_units WHERE path='test_app.py'""")
        await control(e, "extend")
        before = live(e)
        with closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other:

            def collide(attempt):
                if attempt == 1:
                    unrelated(e)
                else:
                    other.execute("BEGIN IMMEDIATE")

            with after_read(iv.verified_trial, collide) as seen:
                assert await atlas.fill(e, PID) == 0
            other.rollback()
        assert len(seen) == 2 and model.await_count == 1
        assert live(e) == before and iv.trial(e.db, PID)["state"] == "BUILDING"
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='INDEX_BUILD_COMPLETED'"
        ).fetchone()
        assert (
            e.db.execute(
                "SELECT COUNT(*) FROM atlas_variant WHERE proposal IS NULL"
            ).fetchone()[0]
            > 0
        )
        again = Engine(e.cfg, e.cwd)
        again.daemon = True
        try:
            with after_read(
                iv.verified_trial, lambda i: unrelated(again) if i == 1 else None
            ) as seen:
                n = await atlas.fill(again, PID)
            assert len(seen) == 2 and model.await_count == 2
            t = iv.trial(again.db, PID)
            assert 0 < n < t["units"] and t["state"] == "READY"
            assert iv.checksum(again.db, PID, t, complete=True) == (
                t["baseline"],
                t["candidate"],
            )
        finally:
            again.db.close()


@host
@run
async def test_stale_evaluation_cannot_publish_or_repeat_npu(e):
    with encoder() as model:
        await ready(e)
        n = model.await_count
        with (
            after_read(iv.assess, lambda _: drift(e.db)),
            pytest.raises(ValueError, match="trial changed"),
        ):
            await control(e, "evaluate")
        assert model.await_count == n + 1
        assert iv.trial(e.db, PID)["state"] == "READY"
        assert view(e)["items"][0]["stage"] == "EXPERIMENT_RUNNING"
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='MODEL_EVALUATION_COMPLETED'"
        ).fetchone()


@host
@run
async def test_heartbeat_during_evaluation_rechecks_fingerprint_only(e):
    with encoder() as model:
        await ready(e)
        n = model.await_count
        with after_read(iv.assess, lambda _: unrelated(e)) as seen:
            await control(e, "evaluate")
        assert len(seen) == 1 and model.await_count == n + 1
        assert view(e)["items"][0]["stage"] == "VALIDATED"


@host
@run
async def test_cancel_during_read_leaves_no_writer(e):
    with encoder():
        await ready(e)
        await control(e, "evaluate")
        before = live(e)
        entered = threading.Event()
        release = threading.Event()
        reader = iv.verified_trial

        def slow(*args):
            entered.set()
            assert release.wait(5)
            return reader(*args)

        with patch.object(iv, "verified_trial", side_effect=slow):
            work = asyncio.create_task(control(e, "activate"))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                assert not e.db.in_transaction
                unrelated(e)
                with pytest.raises(iv.Busy):
                    await control(e, "activate")
                work.cancel()
                await asyncio.sleep(0.01)
                assert not work.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await work
        assert live(e) == before and not e.db.in_transaction and not e.index_controls
        assert iv.trial(e.db, PID)["state"] == "EVALUATED"


@host
@run
async def test_writer_contention_restores_connection_timeout(e):
    with (
        encoder(),
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):
        ident = await pending(e)
        timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(iv.Busy):
            await control(e, "extend", proposal=ident)
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
        assert not e.db.in_transaction and not iv.trial(e.db, PID)
        other.rollback()
        await control(e, "extend", proposal=ident)
        assert iv.trial(e.db, PID)["state"] == "BUILDING"


@host
@run
async def test_revoke_control_and_rollback_fault(e):
    with encoder():
        await ready(e)
        await control(e, "evaluate")
        before = live(e)
        t = iv.trial(e.db, PID)
        op = iv.Control(
            action="activate",
            confirmed=True,
            revision=t["revision"],
            id=t["id"],
            epoch=iv.alias(e.db, PID)[0],
            receipt=t["receipt"],
        )
        checks = []

        def check():
            if checks:
                raise PermissionError("expired")
            checks.append(True)

        with pytest.raises(PermissionError):
            await iv.perform(e, PID, op, check)
        assert live(e) == before
        await control(e, "activate")
        active = live(e)
        with (
            after_read(
                iv.verified_trial,
                lambda _: e.db.execute(
                    "UPDATE atlas_variant SET original=? WHERE path='app.py'",
                    (vector(False),),
                ),
            ),
            pytest.raises(ValueError, match="trial changed"),
        ):
            await control(e, "rollback")
        assert live(e) == active and iv.trial(e.db, PID)["state"] == "ACTIVE"


@host
@run
async def test_last_batch_and_ready_event_are_atomic(e):
    with encoder():
        await init(e)
        await control(e, "extend")
        e.db.execute("""CREATE TRIGGER stop_ready BEFORE INSERT ON events
            WHEN NEW.event_type='INDEX_BUILD_COMPLETED'
            BEGIN SELECT RAISE(ABORT,'test fault'); END;""")
        before = list(
            map(
                tuple,
                e.db.execute(
                    "SELECT path,seq,proposal FROM atlas_variant ORDER BY path,seq"
                ),
            )
        )
        with pytest.raises(sqlite3.IntegrityError):
            await atlas.fill(e, PID)
        assert iv.trial(e.db, PID)["state"] == "FAILED"
        assert before == list(
            map(
                tuple,
                e.db.execute(
                    "SELECT path,seq,proposal FROM atlas_variant ORDER BY path,seq"
                ),
            )
        )
        assert not iv.trial(e.db, PID)["candidate"]

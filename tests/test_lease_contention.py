"""SQLite WAL collisions at the device boundary. Disposable stores and local sockets."""

import asyncio
import sqlite3
import time
from contextlib import closing, contextmanager
from unittest.mock import AsyncMock, patch

import pytest

from worker import lab_backup, local_order, memory
from worker import lab_workloads as hw
from worker.engine import Engine

from . import test_warm_encoder as warm
from .lease_contention import probe
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@contextmanager
def writer(e):
    with closing(
        sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
    ) as other:
        assert other.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        yield other


def current(e):
    return e.db.execute(
        "SELECT token,state,heartbeat FROM lab_workloads WHERE device='NPU'"
    ).fetchone()


async def ack(request):
    assert request["op"] == "barrier-v1"
    return {"idle": request["nonce"]}


async def held(e, other):
    async def work(_):
        hw.sent(True)
        hw.sent(False)
        other.execute("BEGIN IMMEDIATE")
        return "ok"

    assert await hw.accelerated(e, work, None) == "ok"
    assert not e.workload_tokens and not e.db.in_transaction and hw.DEVICE.get() is None
    token = current(e)["token"]
    assert e.npu_retirement == (token, False)
    return token


@run
async def test_timing_and_contended_success(e):
    timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
    with writer(e) as other:
        data = await probe(e, other, "success")
    assert data["calls"] == 1 and data["outcome"] == "ack"
    assert data["tick_ms"] < 500 and data["return_ms"] < 500
    assert data["after_retry"] == "FREE"
    assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout


@run
async def test_standalone_retry_only_under_lock_and_exact_token(e):
    observer = Engine(e.cfg, e.cwd)
    try:
        attempt = AsyncMock(return_value="new")
        with writer(e) as other:
            token = await held(e, other)
            assert hw.reason(e, "NPU") == "busy"
            local = hw.projection(e, None)[1]
            assert local[0]["state"] == "VERIFYING" and token not in str(local)
            assert current(observer)["state"] == "ACTIVE"
            with pytest.raises(ValueError, match="reconcile local jobs"):
                lab_backup.require_idle(e)
            with pytest.raises(hw.Busy):
                await hw.accelerated(e, attempt, None)
            other.rollback()
            with hw.npu_lock(observer):
                await hw.reconcile(e)
                assert current(observer)["token"] == token
                with pytest.raises(hw.Busy):
                    await hw.accelerated(e, attempt, None)
            with pytest.raises(hw.Busy):
                await hw.accelerated(observer, attempt, None)
            assert not attempt.called
            assert await hw.accelerated(e, attempt, None) == "new"
            assert attempt.await_count == 1 and not current(e) and not e.npu_retirement
            lab_backup.require_idle(e)
    finally:
        observer.db.close()


@run
async def test_cancel_after_send_keeps_fence_until_verified(e):
    entered = asyncio.Event()
    calls = 0

    async def stuck(_):
        nonlocal calls
        calls += 1
        hw.sent(True)
        entered.set()
        await asyncio.Event().wait()

    with writer(e) as other, patch.object(memory, "embed", new=stuck):
        request = asyncio.create_task(
            memory.leased_embed(e, [{"task": "query", "text": "fixture"}])
        )
        await asyncio.wait_for(entered.wait(), 2)
        token, state, beat = current(e)
        assert state == "ACTIVE"
        other.execute("BEGIN IMMEDIATE")
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert e.npu_retirement == (token, True) and not e.semantic_queue
        assert not e.workload_tokens
        hw.heartbeat(e)
        assert tuple(current(e)) == (token, "ACTIVE", beat)
        with patch.object(hw, "inactive", return_value=False) as inactive:
            await hw.reconcile(e, startup=True)
            assert not inactive.called
            other.rollback()
            await hw.reconcile(e)
            assert inactive.await_count == 1
        assert current(e)["state"] == "VERIFYING" and not e.npu_retirement
        with pytest.raises(hw.Busy):
            await hw.accelerated(e, stuck, None)
        assert calls == 1
        e.encoder_retry = 0
        with (
            patch.object(hw, "inactive", return_value=True),
            patch.object(local_order, "exchange", side_effect=ack),
        ):
            await hw.reconcile(e)
        assert not current(e)


@run
async def test_lost_receipt_on_restart_requires_real_nonce_and_idle(e):
    with writer(e) as other:
        token = await held(e, other)
    observer = Engine(e.cfg, e.cwd)
    try:
        with (
            patch.object(hw, "inactive", return_value=True),
            patch.object(
                local_order, "exchange", return_value={"idle": "forged"}
            ) as fake,
        ):
            await hw.reconcile(observer, startup=True)
            await hw.reconcile(observer, startup=True)
            assert fake.await_count == 1
        assert current(observer)["token"] == token
        with pytest.raises(hw.Busy):
            await hw.accelerated(observer, AsyncMock(), None)
        observer.encoder_retry = 0
        with (
            patch.object(hw, "inactive", return_value=True),
            patch.object(local_order, "exchange", side_effect=ack),
        ):
            await hw.reconcile(observer, startup=True)
        assert not current(observer)
        # Another owner acquired and then lost the same lane. The original
        # process must never apply its old ACK to that different attempt.
        with hw.npu_lock(observer):
            new = hw.claim(observer, "device-NPU", "NPU", "EMBEDDINGS", "replacement")
            assert new != token
        with patch.object(hw, "encoder_drained", return_value=False):
            await hw.reconcile(e)
        assert not e.npu_retirement and current(e)["token"] == new
        hw.release(observer, new)
    finally:
        observer.db.close()


@run
async def test_blocked_commit_after_barrier_does_not_repeat_probe(e):
    t = hw.claim(e, "device-NPU", "NPU", "EMBEDDINGS", "fixture")
    hw.release(e, t, uncertain=True)
    with writer(e) as other:

        async def late_write(request):
            other.execute("BEGIN IMMEDIATE")
            return await ack(request)

        with (
            patch.object(hw, "inactive", return_value=True),
            patch.object(local_order, "exchange", side_effect=late_write) as barrier,
        ):
            await hw.reconcile(e)
            assert current(e)["state"] == "VERIFYING" and e.npu_retirement == (t, False)
            await hw.reconcile(e)
            other.rollback()
            await hw.reconcile(e)
            assert not current(e) and barrier.await_count == 1


@run
async def test_busy_heartbeat_cannot_refresh_or_reap_active_owner(e):
    other = Engine(e.cfg, e.cwd)

    async def work(_):
        token = current(e)["token"]
        e.db.execute("UPDATE lab_workloads SET heartbeat=1 WHERE token=?", (token,))
        with writer(e) as db:
            db.execute("BEGIN IMMEDIATE")
            start = time.monotonic()
            hw.heartbeat(e)
            assert time.monotonic() - start < 0.5
            assert current(e)["heartbeat"] == 1
            db.rollback()
        with patch.object(hw, "encoder_drained", return_value=True) as drained:
            await hw.reconcile(other, startup=True)
            assert not drained.called and current(e)["token"] == token
        hw.heartbeat(e)
        assert current(e)["heartbeat"] > 1

    try:
        await hw.accelerated(e, work, None)
        assert not current(other)
    finally:
        other.db.close()


@run
async def test_warm_session_ack_while_database_is_busy(e):
    with writer(e) as other:
        async with warm.fixture(e) as (log, _, _):
            assert await warm.query(e) == [warm.BLOB]
            other.execute("BEGIN IMMEDIATE")
        assert log[-1] == "stop" and e.npu_retirement == (current(e)["token"], False)
        other.rollback()
        with patch.object(hw, "encoder_drained", return_value=False) as drained:
            await hw.reconcile(e)
            assert not drained.called and not current(e)


@run
async def test_warm_session_invalid_ack_cannot_release_on_write_retry(e):
    with writer(e) as other:
        async with warm.fixture(e, bad_close=True):
            assert await warm.query(e) == [warm.BLOB]
            other.execute("BEGIN IMMEDIATE")
        assert e.npu_retirement == (current(e)["token"], True)
        other.rollback()
        with patch.object(hw, "encoder_drained", return_value=False):
            await hw.reconcile(e)
        assert current(e)["state"] == "VERIFYING"


@run
async def test_integrity_error_is_not_a_retry_receipt(e):
    async def corrupt(_):
        e.db.execute("""CREATE TRIGGER reject_finish BEFORE DELETE ON lab_workloads
         BEGIN SELECT RAISE(ABORT,'fixture'); END;""")

    with pytest.raises(sqlite3.IntegrityError):
        await hw.accelerated(e, corrupt, None)
    assert not getattr(e, "npu_retirement", None)
    assert not e.db.in_transaction and current(e)["state"] == "ACTIVE"


def crash_fixture():
    """Only invoked by the disposable child below. Leave its WAL writer open."""
    import os
    import sys

    from worker.policy import ROOT, load
    from worker.store import Store

    cfg = load(ROOT / "config.example.toml")
    cfg.workspace_root = sys.argv[2]
    store = Store(cfg, existing=True)
    with writer(store) as db:

        async def final_packet(_):
            hw.sent(True)
            hw.sent(False)
            db.execute("BEGIN IMMEDIATE")
            return "complete"

        result = asyncio.run(hw.accelerated(store, final_packet, None))
        if result == "complete" and store.npu_retirement == (
            current(store)["token"],
            False,
        ):
            os._exit(73)


@run
async def test_loss_of_owner_process_forgets_uncommitted_ack(e):
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import sys; sys.path.insert(0,sys.argv[1]); from tests.test_lease_contention import crash_fixture; crash_fixture()",
        str(root),
        str(e.root),
        env={"TEST_ISOLATION": "1", "PATH": "/usr/bin"},
        cwd=e.root,
    )
    try:
        assert await asyncio.wait_for(process.wait(), 10) == 73
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert current(e)["state"] == "ACTIVE" and not getattr(e, "npu_retirement", None)
    attempted = AsyncMock()
    with pytest.raises(hw.Busy):
        await hw.accelerated(e, attempted, None)
    assert not attempted.called
    with (
        patch.object(hw, "inactive", return_value=True),
        patch.object(
            local_order, "exchange", return_value={"idle": "stale"}
        ) as barrier,
    ):
        await hw.reconcile(e, startup=True)
        assert current(e) and barrier.await_count == 1
    e.encoder_retry = 0
    with (
        patch.object(hw, "inactive", return_value=True),
        patch.object(local_order, "exchange", side_effect=ack),
    ):
        await hw.reconcile(e, startup=True)
    assert (
        not current(e) and e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    )


@run
async def test_order_ready_is_published_once_without_repeating_inference(e):
    from .test_local_order import PEAK, setup

    codex, kimi = setup(e)

    async def blocked(_):
        other.execute("BEGIN IMMEDIATE")
        return PEAK

    with (
        writer(e) as other,
        patch.object(local_order, "encode", side_effect=blocked) as device,
        patch.object(local_order, "present", return_value=True),
    ):
        start = time.monotonic()
        await local_order.cycle(e)
        assert time.monotonic() - start < 0.5
        assert local_order.status(e)["state"] == "BUSY"
        assert not e.db.execute("SELECT 1 FROM local_order").fetchone()
        assert "Написать" not in repr(e.order_pending)
        other.rollback()
        await hw.reconcile(e)
        await local_order.cycle(e)
        await local_order.cycle(e)
        assert local_order.report(e, "demo")["matches"][0]["score"] == 92
        assert not e.order_pending and device.await_count == 1
        assert not codex.calls and not kimi.calls and not e.all()
        assert (
            e.db.execute(
                "SELECT count(*) FROM events WHERE event_type='LOCAL_ORDER_READY'"
            ).fetchone()[0]
            == 1
        )


@run
async def test_order_receipt_dropped_if_archived_before_retry(e):
    from .test_local_order import PEAK, setup

    setup(e)

    async def blocked(_):
        other.execute("BEGIN IMMEDIATE")
        return PEAK

    with (
        writer(e) as other,
        patch.object(local_order, "encode", side_effect=blocked) as device,
        patch.object(local_order, "present", return_value=True),
    ):
        await local_order.cycle(e)
        other.rollback()
        e.db.execute("UPDATE registry SET archived=1")
        await hw.reconcile(e)
        await local_order.cycle(e)
        assert not e.order_pending and device.await_count == 1 and not e.all()
        assert not e.db.execute("SELECT 1 FROM local_order").fetchone()
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='LOCAL_ORDER_READY'"
        ).fetchone()


@run
async def test_busy_reconciliation_preserves_cpu_fence_and_unit_until_next_tick(e):
    unit = "kimi-worker-" + "3" * 32 + ".service"
    with hw.worker(e, "slot-0", "fixture", "TEST"):
        e.db.execute("INSERT INTO units VALUES(?,?,1)", (unit, "fixture"))
    with writer(e) as other, patch.object(hw, "inactive", return_value=True):
        other.execute("BEGIN IMMEDIATE")
        start = time.monotonic()
        await hw.reconcile(e)
        assert time.monotonic() - start < 0.5
        assert e.db.execute("SELECT unit FROM units").fetchone()[0] == unit
        assert hw.occupied(e)
        other.rollback()
        # Even if the associated unit has just been cleared, releasing the
        # CPU lane is an independent write which may face a new collision.
        e.db.execute("DELETE FROM units WHERE unit=?", (unit,))
        other.execute("BEGIN IMMEDIATE")
        start = time.monotonic()
        await hw.reconcile(e)
        assert time.monotonic() - start < 0.5 and hw.occupied(e)
        other.rollback()
        await hw.reconcile(e)
        assert not hw.occupied(e)


@run
async def test_pending_order_must_not_publish_old_card_set_or_enqueue_cloud(e):
    from worker import board

    from .test_local_order import PEAK, setup

    codex, kimi = setup(e)

    async def blocked(_):
        other.execute("BEGIN IMMEDIATE")
        return PEAK

    with (
        writer(e) as other,
        patch.object(local_order, "encode", side_effect=blocked) as device,
        patch.object(local_order, "present", return_value=True),
    ):
        await local_order.cycle(e)
        other.rollback()
        key = local_order.snapshot(e, "demo")[0][0][0]
        board.save(e, board.lookup(e, key) | {"title": "Updated title"})
        assert local_order.publish(e)
        assert not e.order_pending and device.await_count == 1 and not e.all()
        assert not codex.calls and not kimi.calls
        assert not e.db.execute("SELECT 1 FROM local_order").fetchone()
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='LOCAL_ORDER_READY'"
        ).fetchone()

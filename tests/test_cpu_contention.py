"""CPU release and independent test publication under real WAL contention."""

import asyncio
import sqlite3
from unittest.mock import patch

import pytest

from worker import lab_backup, lab_evaluation, runtime
from worker import lab_workloads as hw
from worker.engine import Engine
from worker.store import WriterBusy, bounded_writer

from .cpu_contention import CASES, probe
from .test_lab_evaluation import sample, stage, who
from .test_lab_workloads import rows, task
from .test_lease_contention import writer
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


@host
@pytest.mark.parametrize("case", CASES)
def test_real_unit_and_terminal_states(e, case):
    with writer(e) as other:
        out = asyncio.run(asyncio.wait_for(probe(e, other, case), 20))
        checked = case not in {"slot", "cancel"}
        assert out["outcome"] == {"slot": "returned", "cancel": "cancelled"}.get(
            case, "checked"
        )
        assert out["timer_ms"] < 500 and out["return_ms"] < 1000
        if case in {"rpc", "web"}:
            kind = "TOOL_COMPLETED" if case == "rpc" else "PROVIDER_CHANGED"
            assert (
                e.db.execute(
                    """SELECT COUNT(*) FROM events WHERE event_type=?
                    AND (json_extract(sanitized_payload,'$.tool')='kimi_test'
                    OR json_extract(sanitized_payload,'$.action')='test')""",
                    (kind,),
                ).fetchone()[0]
                == 1
            )
        assert out["tested"] is checked
        assert out["unit_stops"] == int(checked)
        assert out["test_events"] == int(checked)
        assert out["at_return"] == (
            "FREE" if case in {"unit", "result"} else "VERIFYING"
        )
        assert out["after_reconcile"] == "FREE" and not out["remaining_units"]
        assert runtime.job_context.get() is None and not e.workload_tokens


def defer(e, other, key="cpu", unit=None):
    with e.slot("BALANCED", task(key)):
        if unit:
            e.db.execute("INSERT INTO units VALUES(?,?,1)", (unit, key))
        other.execute("BEGIN IMMEDIATE")
    return e.cpu_retirements["slot-0"]


@run
async def test_busy_slot_is_fenced_and_heartbeat_cannot_extend_it(e):
    e.cfg.max_parallel_tasks = 1
    with writer(e) as other:
        token = defer(e, other)
        assert token not in str(rows(e)) and rows(e)[0]["state"] == "VERIFYING"
        heartbeat = rows(e)[0]["heartbeat"]
        assert not e.workload_tokens and not e.reserved
        with pytest.raises(ValueError, match="busy"), e.slot("BALANCED", task("next")):
            pytest.fail("leased twice")
        with pytest.raises(ValueError):
            lab_backup.require_idle(e)
        await hw.reconcile(e)
        assert rows(e) and e.cpu_retirements
        other.rollback()
    hw.heartbeat(e)
    assert rows(e)[0]["heartbeat"] == heartbeat
    with e.lock("slot-0"):
        await hw.reconcile(e)
        assert rows(e)
    await hw.reconcile(e)
    assert not rows(e) and not e.cpu_retirements
    with e.slot("BALANCED", task("next")):
        assert rows(e)[0]["state"] == "ACTIVE"


@run
async def test_stale_cleanup_never_retires_a_successor(e):
    other = Engine(e.cfg, e.cwd)
    try:
        with writer(e) as db:
            old = defer(e, db)
            db.rollback()
        await hw.reconcile(other, startup=True)
        assert not rows(e)
        with other.slot("BALANCED", task("next")):
            new = other.db.execute("SELECT token FROM lab_workloads").fetchone()[0]
            assert new != old
            await hw.reconcile(e)
            assert rows(e)[0]["state"] == "ACTIVE"
            assert e.cpu_retirements
        # Simulate another active row after the flock is released.
        with other.lock("slot-0"):
            token = hw.claim(other, "slot-0", "CPU", "TEST", "replacement")
        await hw.reconcile(e)
        assert not e.cpu_retirements and rows(e)[0]["state"] == "ACTIVE"
        assert (
            other.db.execute("SELECT token FROM lab_workloads").fetchone()[0] == token
        )
        hw.release(other, token)
    finally:
        other.db.close()


@run
async def test_uncertain_unit_stays_fenced_through_restart(e):
    second = Engine(e.cfg, e.cwd)
    unit = "kimi-worker-" + "b" * 32 + ".service"
    try:
        with writer(e) as db:
            defer(e, db, unit=unit)
            db.rollback()
        with patch.object(hw, "inactive", return_value=False):
            await hw.reconcile(e)
            assert not e.cpu_retirements
            await hw.reconcile(second, startup=True)
            assert rows(second)[0]["state"] == "VERIFYING"
            assert not second.providers.stopped(task("cpu"))
            with pytest.raises(ValueError, match="cleanup pending"):
                await hw.confirm_cpu(second, "cpu")
        with patch.object(hw, "inactive", return_value=True):
            await hw.reconcile(second)
            assert not rows(e) and e.providers.stopped(task("cpu"))
    finally:
        second.db.close()


@run
async def test_confirmation_timeout_cancel_and_recovery(e):
    with writer(e) as db:
        defer(e, db)
        e.db.execute("PRAGMA busy_timeout=35")
        with pytest.raises(WriterBusy):
            await hw.confirm_cpu(e, "cpu")
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 35
        e.db.execute("PRAGMA busy_timeout=3000")
        waiter = asyncio.create_task(hw.confirm_cpu(e, "cpu"))
        await asyncio.sleep(0.01)
        assert not e.db.in_transaction and e.cpu_retirements and not waiter.done()
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        db.rollback()
        await hw.confirm_cpu(e, "cpu")
        assert not rows(e) and not e.cpu_retirements


@run
async def test_no_retry_of_body_and_integrity_errors_propagate(e):
    calls = 0
    with pytest.raises(WriterBusy):
        async with bounded_writer(e):
            calls += 1
            e.db.execute("INSERT INTO signals VALUES('test','aborted')")
            exc = sqlite3.OperationalError("locked")
            exc.sqlite_errorcode = sqlite3.SQLITE_LOCKED
            raise exc
    assert calls == 1 and not e.db.in_transaction
    assert not e.db.execute("SELECT 1 FROM signals").fetchone()
    with (
        patch.object(hw, "_finish", side_effect=sqlite3.IntegrityError),
        pytest.raises(sqlite3.IntegrityError),
        e.slot("BALANCED", task("cpu")),
    ):
        pass
    assert not getattr(e, "cpu_retirements", None) and rows(e)
    await hw.reconcile(e, startup=True)
    assert not rows(e)


@host
@run
async def test_result_wait_revocation_cancellation_and_status_change(e):
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
    i = t["task_id"]
    for change in ("cancel", "timeout", "policy", "job", "snapshot"):
        if change == "snapshot":
            pages(e, i)
            assert e.task(i)["reviewed"] == t["result_revision"]
        with writer(e) as db:

            async def block(*args, db=db, **kw):
                db.execute("BEGIN IMMEDIATE")
                return 0, "test-only"

            with patch.object(runtime, "offline", new=block):
                e.db.execute(
                    f"PRAGMA busy_timeout={55 if change == 'timeout' else 3000}"
                )
                result = asyncio.create_task(e.test(i))
                await asyncio.sleep(0.01)
                assert (
                    not result.done() and db.in_transaction and not e.db.in_transaction
                )
                old = e.cfg.default_mode
                if change == "cancel":
                    result.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await result
                elif change == "timeout":
                    with pytest.raises(WriterBusy):
                        await result
                else:
                    if change == "policy":
                        e.cfg.default_mode = "SAFE"
                    elif change == "job":
                        db.execute(
                            "UPDATE jobs SET body=json_set(body,'$.owner','changed') WHERE id=?",
                            (i,),
                        )
                    else:
                        (e.folder(i) / (t["result_revision"] + ".json")).write_text(
                            "{}"
                        )
                    db.commit()
                    with pytest.raises(
                        ValueError, match="test scope changed|snapshot mismatch"
                    ):
                        await result
                db.rollback()
                e.cfg.default_mode = old
                e.db.execute("PRAGMA busy_timeout=3000")
                await hw.reconcile(e)
                assert not rows(e) and not e.db.in_transaction
                current = e.task(i)
                if change == "snapshot":
                    assert current["reviewed"] is None and not current["cursor"]
                assert (
                    current["tested"] is None
                    and not current["approval"]
                    and not current["tests"]
                )
                assert not e.db.execute(
                    "SELECT 1 FROM events WHERE event_type='TEST_COMPLETED'"
                ).fetchone()


@host
@run
async def test_failed_save_rolls_back_completion_event(e):
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
    e.db.execute("""CREATE TRIGGER reject_test BEFORE INSERT ON jobs
        WHEN json_extract(NEW.body,'$.tested') IS NOT NULL
        BEGIN SELECT RAISE(ABORT,'test rollback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="test rollback"):
        await e.test(t["task_id"])
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type='TEST_COMPLETED'"
    ).fetchone()
    assert not e.task(t["task_id"])["tested"] and not rows(e)


@host
@run
async def test_evaluation_waits_for_confirmed_cleanup(e):
    e.register(e.cwd, "demo")
    args, _ = await stage(e)
    raw = sample(e)
    release = hw.release
    with writer(e) as db:

        def after(engine, token):
            db.execute("BEGIN IMMEDIATE")
            asyncio.get_running_loop().call_later(0.1, db.rollback)
            release(engine, token)

        with (
            patch.object(hw, "release", after),
            patch.object(runtime, "run", wraps=runtime.run) as called,
        ):
            out = await lab_evaluation.run(*args, *who, raw, shadow=True)
        assert out["shadow"] and called.await_count == 1 and not rows(e)
        assert (
            e.db.execute(
                "SELECT COUNT(*) FROM events WHERE event_type='LAB_EXTENSION_EVALUATED'"
            ).fetchone()[0]
            == 1
        )


@host
@run
async def test_takeover_waits_for_cleanup_without_author_approval(e):
    async def midway(*args):
        raise runtime.Failure("quota")

    with patch.object(runtime, "invoke", midway):
        t = await submit(e)
    i = t["task_id"]
    pages(e, i)
    release = hw.release
    with writer(e) as db:

        def after(engine, token):
            db.execute("BEGIN IMMEDIATE")
            asyncio.get_running_loop().call_later(0.1, db.rollback)
            release(engine, token)

        with (
            patch.object(hw, "release", after),
            patch.object(runtime, "offline", wraps=runtime.offline) as called,
        ):
            result = await e.takeover(i, "sed -i 's/a-b/a+b/' app.py")
    assert (
        result["status"] == "REVIEW_PENDING" and called.await_count == 1 and not rows(e)
    )
    assert not e.task(i)["tested"] and not e.task(i)["approval"]
    with pytest.raises(ValueError):
        e.apply(i, result["result_revision"])


@run
async def test_notification_exhaustion_cannot_publish_or_replace_a_verdict(e):
    with writer(e) as db:
        db.execute("BEGIN IMMEDIATE")
        e.db.execute("PRAGMA busy_timeout=35")
        assert not await e.notify_test("TOOL_COMPLETED", source="worker")
        with pytest.raises(ValueError):
            await e.notify_test("TEST_COMPLETED")
        assert (
            not e.db.in_transaction
            and e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 35
        )
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type IN ('TOOL_COMPLETED','TEST_COMPLETED')"
        ).fetchone()


@host
@run
async def test_prevent_rpc_output_after_revocation(e):
    import tempfile
    from pathlib import Path

    from worker import ipc

    e.daemon = True
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
    original = e.notify_test

    async def revoke(*args, **kwargs):
        await original(*args, **kwargs)
        e.cfg.allowed_projects["demo"].providers = ["kimi"]

    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp,
        patch.object(ipc, "address", return_value=Path(tmp) / "s"),
        patch.object(Path, "cwd", return_value=e.cwd),
        patch.object(e, "notify_test", new=revoke),
    ):
        async with await ipc.listen(e, ipc.address(), reload=False):
            with pytest.raises(ValueError, match="request refused"):
                await ipc.call("kimi_test", {"task_id": t["task_id"]})
    assert not e.providers.data_allowed(t, "codex", client=True)
    assert e.task(t["task_id"])["tested"] == t["result_revision"]


@run
async def test_standalone_retry_on_next_admission(e):
    assert not e.daemon
    e.cfg.max_parallel_tasks = 1
    with writer(e) as db:
        defer(e, db)
        db.rollback()
    with e.slot("BALANCED", task("next")):
        assert not e.cpu_retirements and rows(e)[0]["state"] == "ACTIVE"
        assert e.db.execute("SELECT owner FROM lab_workloads").fetchone()[0] == "next"
    assert not rows(e)


@host
@run
async def test_real_unit_cleanup_exhaustion_and_cancellation(e):
    # A confirmed stop can outlive the write budget. Retain the unit and
    # workload until a subsequent probe under the slot lock.
    inactive = hw.inactive
    for reason in ("timeout", "cancel"):
        with writer(e) as db:
            ready = asyncio.Event()

            async def block(unit, ready=ready, db=db):
                assert await inactive(unit)
                db.execute("BEGIN IMMEDIATE")
                ready.set()
                return True

            with patch.object(hw, "inactive", new=block):
                e.db.execute(
                    f"PRAGMA busy_timeout={60 if reason == 'timeout' else 3000}"
                )
                with e.slot("BALANCED", task("blocked")):
                    command = runtime.base(e.cfg) + [
                        "--remount-ro",
                        "/",
                        "/usr/bin/true",
                    ]
                    proc = asyncio.create_task(
                        runtime.run(e.cfg, command, b"", 1024, 5)
                    )
                    await asyncio.wait_for(ready.wait(), 5)
                    assert not proc.done() and not e.db.in_transaction
                    if reason == "cancel":
                        proc.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await proc
                    else:
                        with pytest.raises(runtime.Failure, match="uncertain"):
                            await proc
            assert rows(e)[0]["state"] == "VERIFYING"
            assert not e.providers.stopped(task("blocked"))
            assert not e.db.in_transaction and not e.workload_tokens
            db.rollback()
        e.db.execute("PRAGMA busy_timeout=3000")
        await hw.reconcile(e)
        assert not rows(e) and e.providers.stopped(task("blocked"))

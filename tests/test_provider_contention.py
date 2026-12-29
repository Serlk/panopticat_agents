"""Only synthetic projects, two WAL connections and fake adapters."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import lab_workloads as hw
from worker.engine import Engine

from .provider_contention import counts, probe, queued
from .test_lease_contention import writer
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


@pytest.mark.parametrize("pid", ["codex", "kimi"])
def test_failed_dispatch_rolls_back_probe_events_and_turn(e, pid):
    with patch.object(e.providers, "begin", wraps=e.providers.begin) as began:
        result = asyncio.run(probe(e, pid, "abort"))
        assert began.call_count == 1
    assert result == {
        "status": "QUEUED",
        "calls": 0,
        "attempts": 0,
        "probe": False,
        "assignments": 0,
        "turns": 0,
        "error": "IntegrityError",
    }
    assert not e.db.in_transaction and not e.reserved
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    # A new connection can recover the same durable ticket exactly once.
    i = e.all()[0]["task_id"]
    peer = Engine(e.cfg, e.cwd)
    peer.providers.adapters = e.providers.adapters

    async def restart():
        await peer.recover()
        await peer.live[i]
        await peer.schedule(i)

    try:
        asyncio.run(restart())
        row = counts(peer, i, peer.providers.adapters[pid])
        assert row == {
            "status": "COMPLETED",
            "calls": 1,
            "attempts": 1,
            "probe": False,
            "assignments": 1,
            "turns": 1,
        }
    finally:
        peer.db.close()


@pytest.mark.parametrize("pid", ["codex", "kimi"])
def test_timer_and_exactly_one_dispatch(e, pid):
    e.cfg.max_parallel_tasks = 1
    timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
    row = asyncio.run(probe(e, pid, "collision"))
    assert 0 < row.pop("tick_ms") < 500
    assert row == {
        "status": "COMPLETED",
        "calls": 1,
        "attempts": 1,
        "probe": False,
        "assignments": 1,
        "turns": 1,
        "error": None,
    }
    assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
    assert not e.db.in_transaction and not e.reserved and not e.cpu_retirements


@run
async def test_cancel_during_writer_wait_releases_task_and_cpu_lock(e):
    i, a = queued(e, "kimi")
    claim = hw.claim
    with writer(e) as peer:

        def collide(*args, **kwargs):
            token = claim(*args, **kwargs)
            peer.execute("BEGIN IMMEDIATE")
            return token

        with patch.object(hw, "claim", collide):
            future = asyncio.create_task(e.schedule(i))
            await asyncio.sleep(0)
            assert not future.done() and not e.reserved and not e.db.in_transaction
            with e.lock(i), e.lock("slot-0"):
                peer.rollback()
            assert e.cancel(i)["status"] == "CANCELLED"
            await future
    hw.retry_cpu(e)
    assert not e.cpu_retirements
    assert not a.calls and not counts(e, i, a)["assignments"]


@pytest.mark.parametrize("race", ["pause", "capacity", "probe", "cancel"])
def test_external_changes_between_selection_and_commit(e, race):
    i, a = queued(e, "codex")
    if race == "capacity":
        e.providers.save("provider/codex", limit=1)
        e.providers.save("pool/codex", state="CLOSED")
        with patch.object(e, "start"):
            other = e.submit(job(kind="analyze", provider="codex"))["task_id"]
        running = e.task(other)
        running.update(status="RUNNING", owner="codex")
    claim = hw.claim
    with writer(e) as peer:

        def race_claim(*args, **kwargs):
            token = claim(*args, **kwargs)
            if race == "pause":
                peer.execute(
                    "UPDATE provider_state SET body=? WHERE id='provider/codex'",
                    (json.dumps({"paused": True}),),
                )
            if race == "capacity":
                peer.execute(
                    "UPDATE jobs SET body=? WHERE id=?", (json.dumps(running), other)
                )
            if race == "probe":
                peer.execute(
                    "UPDATE provider_state SET body=? WHERE id='pool/codex'",
                    (json.dumps({"probe": "peer", "state": "HALF_OPEN"}),),
                )
            if race == "cancel":
                peer.execute("INSERT INTO signals VALUES(?,'cancel')", (i,))
            return token

        with patch.object(hw, "claim", race_claim):
            asyncio.run(asyncio.wait_for(e.schedule(i), 2))
    assert not a.calls and not counts(e, i, a)["assignments"]
    assert e.get(i)["status"] == (
        "CANCELLED" if race == "cancel" else "WAITING_FOR_PROVIDER"
    )
    assert e.providers.pool(a)["probe"] == ("peer" if race == "probe" else "")


@pytest.mark.parametrize("pid", ["kimi", "codex"])
def test_reconcile_cannot_steal_committed_probe_before_first_unit(e, pid):
    i, a = queued(e, pid)
    peer = Engine(e.cfg, e.cwd)
    peer.providers.adapters = e.providers.adapters
    try:

        async def inspect(t, deps):
            assert not e.db.in_transaction
            assert peer.task(i)["status"] == "RUNNING"
            peer.providers.reconcile_probes()
            assert peer.providers.pool(a)["probe"] == i

        with patch.object(e, "execute", inspect):
            asyncio.run(e.schedule(i))
        peer.providers.reconcile_probes()
        assert not e.providers.pool(a)["probe"]
    finally:
        peer.db.close()


@pytest.mark.parametrize("pid", ["kimi", "codex"])
def test_expired_pool_and_lead_selection_are_read_only(e, pid):
    i, a = queued(e, pid)
    t = e.task(i)
    t["role"] = "lead"
    if pid == "kimi":
        e.db.execute("UPDATE breaker SET state='OPEN',next=1")
    else:
        e.providers.save("pool/codex", state="OPEN", next=1)
    before = e.db.total_changes
    with writer(e) as peer:
        peer.execute("BEGIN IMMEDIATE")
        assert e.providers.choose(t)[0] == pid
        assert e.providers.pool(a)["state"] == "HALF_OPEN"
        assert e.db.total_changes == before
        peer.rollback()
    asyncio.run(e.schedule(i))
    assert e.providers.pool(a)["state"] == "CLOSED" and len(a.calls) == 1


def test_contended_cancellation_reports_busy_and_retry_stops_job(e):
    i, a = queued(e, "kimi")
    with e.lock(i), pytest.raises(ValueError, match="busy"):
        e.cancel(i)
    with writer(e) as peer:
        peer.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="busy"):
            e.cancel(i)
        peer.rollback()
    assert e.get(i)["status"] == "QUEUED"
    assert e.cancel(i)["status"] == "CANCELLED"
    asyncio.run(e.schedule(i))
    assert not a.calls


def test_old_signal_and_handoff_events_survive_failed_commit(e):
    import sqlite3

    i, a = queued(e, "codex")
    t = e.get(i)
    t["previous_owner"] = "kimi"
    e.save(t)
    e.signal(i, "quota")
    e.db.execute("""CREATE TEMP TRIGGER fail_running BEFORE INSERT ON jobs
              WHEN json_extract(NEW.body,'$.status')='RUNNING'
              BEGIN SELECT RAISE(ABORT,'forced rollback'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        asyncio.run(e.schedule(i))
    assert (
        e.db.execute("SELECT reason FROM signals WHERE id=?", (i,)).fetchone()[0]
        == "quota"
    )
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE task_id=? AND event_type IN ('FALLBACK_ACTIVATED','TASK_STARTED','PROVIDER_ASSIGNED')",
        (i,),
    ).fetchone()
    assert not a.calls and e.get(i)["previous_owner"] == "kimi"


@pytest.mark.parametrize("case", ["release", "timeout", "transfer", "cancel", "revoke"])
def test_writer_after_running_before_first_save(e, case):
    i, a = queued(e, "kimi")
    execute = e.execute
    tick = []
    with writer(e) as peer:

        async def hold(t, deps):
            loop = asyncio.get_running_loop()
            assert e.get(i)["status"] == "RUNNING"
            if case == "timeout":
                e.db.execute("PRAGMA busy_timeout=35")
            peer.execute("BEGIN IMMEDIATE")
            if case == "transfer":
                peer.execute(
                    """UPDATE jobs SET body=json_set(body,'$.owner','peer') WHERE id=?""",
                    (i,),
                )
            if case == "revoke":
                e.cfg.allowed_projects["demo"].providers = []
            loop.call_later(0.01, lambda: tick.append(loop.time()))
            loop.call_later(0.12, peer.commit)
            if case == "cancel":
                loop.call_later(0.02, asyncio.current_task().cancel)
            start = loop.time()
            await execute(t, deps)
            assert tick and tick[0] - start < 0.1
            if case in {"timeout", "cancel"}:
                assert peer.in_transaction and i in e.unsent
                assert not a.calls
                peer.commit()

        async def run_case():
            with patch.object(e, "execute", hold):
                await e.schedule(i)
            e._retire_unsent()
            e._retire_unsent()

        asyncio.run(run_case())
    assert not e.unsent
    assert len(a.calls) == int(case == "release")
    state = e.get(i)
    if case == "transfer":
        assert state["owner"] == "peer" and state["status"] == "RUNNING"
        return
    assert (
        state["status"]
        == {
            "cancel": "CANCELLED",
            "timeout": "FAILED",
            "release": "COMPLETED",
            "revoke": "FAILED",
        }[case]
    )
    assert not e.providers.pool(a)["probe"]


@run
async def test_deferred_publication_honors_peer_quota_signal_and_fences_successor(e):
    i, a = queued(e, "kimi")
    execute = e.execute

    async def hold(t, deps):
        with writer(e) as peer:
            peer.execute("BEGIN IMMEDIATE")
            e.db.execute("PRAGMA busy_timeout=1")
            with pytest.raises(ValueError, match="busy"):
                e.cancel(i)
            await execute(t, deps)
            assert i in e.unsent
            peer.rollback()
        e.signal(i, "quota")

    with patch.object(e, "execute", hold):
        await e.schedule(i)
    old = e.unsent[i]
    e._retire_unsent()
    assert (
        e.get(i)["status"] == "WAITING_FOR_PROVIDER" and e.get(i)["reason"] == "quota"
    )
    assert not e.providers.pool(a)["probe"] and not a.calls
    e.unsent[i] = old
    e.providers.save("provider/kimi", paused=True)
    e.db.execute("UPDATE breaker SET probe='successor'")
    e._retire_unsent()
    assert e.providers.pool(a)["probe"] == "successor" and not e.unsent

"""A short synthetic CPU epoch, WAL collisions and durable publication fences."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import lab_backup
from worker import lab_jobs as lab
from worker import lab_registry as reg
from worker import lab_workloads as hw
from worker.engine import Engine

from .test_lab_jobs import change, queued
from .test_lease_contention import writer
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def collide(e, case):
    i, req = queued(e, epochs=2 if case == "pause" else 1)
    original = lab.epoch
    arrivals = asyncio.Event()
    staged = []
    put = reg.put

    def stage(*args):
        digest = put(*args)
        if arrivals.is_set():
            staged.append(reg.path_for(e.root, args[1], digest))
        return digest

    with writer(e) as db:

        async def hold(*args):
            result = await original(*args)
            db.execute("BEGIN IMMEDIATE")
            arrivals.set()
            return result

        with (
            patch.object(lab, "epoch", side_effect=hold) as called,
            patch.object(reg, "put", new=stage),
        ):
            e.db.execute(f"PRAGMA busy_timeout={75 if case == 'timeout' else 3000}")
            runner = asyncio.create_task(e.schedule(i))
            await asyncio.wait_for(arrivals.wait(), 5)
            await asyncio.sleep(0.015)
            assert not e.db.in_transaction and db.in_transaction and not runner.done()
            assert lab.get(e, i)["epoch"] == 0 and not reg.entries(
                e, lab.get(e, i)["scope"], "model"
            )
            if case in {"timeout", "interrupt"}:
                if case == "interrupt":
                    runner.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await runner
                else:
                    await asyncio.wait_for(runner, 1)
                assert e.training_retirement[0] == i
                assert hw.projection(e, "demo")[1][0]["state"] == "VERIFYING"
                with pytest.raises(ValueError):
                    lab_backup.require_idle(e)
                await lab.check_orphan(e)
                assert e.training_retirement
                db.rollback()
                await lab.check_orphan(e)
                assert not e.training_retirement
            else:
                db.rollback()
                if case in {"pause", "cancel"}:
                    change(e, i, case)
                if case == "revoke":
                    reg.revoke(e, "demo", req.dataset, req.version, req.digest)
                if case == "replace":
                    e.db.execute("UPDATE lab_leases SET acquired=acquired+1")
                if case == "tamper":
                    assert len(staged) == 2
                    staged[0].write_bytes(b"invalid")
                await asyncio.wait_for(runner, 2)
            assert called.await_count == 1 and not e.db.in_transaction
    return i


@host
@pytest.mark.parametrize(
    "case",
    ["ok", "revoke", "pause", "cancel", "timeout", "interrupt", "replace", "tamper"],
)
def test_epoch_wait_never_reruns_or_publishes_invalid_input(e, case):
    i = asyncio.run(asyncio.wait_for(collide(e, case), 12))
    job = lab.get(e, i)
    models = reg.entries(e, job["scope"], "model")
    lease = e.db.execute("SELECT run FROM lab_leases").fetchone()
    if case == "replace":
        assert (
            lease[0] == i
            and not models
            and job["epoch"] == 0
            and job["status"] == "RUNNING"
        )
        return
    assert not lease
    if case in {"ok", "pause"}:
        assert job["epoch"] == 1 and len(job["history"]) == 1
        cp = json.loads(reg.read(e.root, job["scope"], job["checkpoint"]))
        assert cp["epoch"] == 1 and cp["run"] == i
    else:
        assert job["epoch"] == 0 and not job["checkpoint"]
    if case == "ok":
        assert job["status"] == "COMPLETED" and len(models) == 1
        assert (
            models[0]["status"] == "CANDIDATE" and models[0]["deployment"] == "OFFLINE"
        )
    else:
        assert not models
        if case in {"timeout", "interrupt", "pause"}:
            assert job["status"] == "PAUSED"
        elif case == "cancel":
            assert job["status"] == "CANCELLED" and not job["intent"]
        else:
            assert job["status"] == "FAILED"


@host
@run
async def test_finished_job_cleanup_contention_restart(e):
    i, _ = queued(e, epochs=1)
    finish = lab.finish
    with writer(e) as db:

        def contend(*args):
            db.execute("BEGIN IMMEDIATE")
            finish(*args)

        with patch.object(lab, "finish", new=contend):
            await e.schedule(i)
        assert e.training_retirement[0] == i
        t = lab.get(e, i)
        assert t["status"] == "COMPLETED" and t["epoch"] == 1
        db.rollback()
    second = Engine(e.cfg, e.cwd)
    try:
        # Simulate the normal daemon recovery boundary after proving unit stop.
        lab.reconcile(second)
        assert (
            lab.get(second, i) == t
            and not second.db.execute("SELECT 1 FROM lab_leases").fetchone()
        )
        await lab.check_orphan(e)
        assert (
            not e.training_retirement and len(reg.entries(e, t["scope"], "model")) == 1
        )
    finally:
        second.db.close()


@host
@run
async def test_cancel_before_staging_leaves_no_new_blobs(e):
    i, _ = queued(e, epochs=1)
    original = lab.epoch

    async def cancel(*args):
        result = await original(*args)
        change(e, i, "cancel")
        return result

    with (
        patch.object(lab, "epoch", new=cancel),
        patch.object(reg, "put", wraps=reg.put) as staged,
    ):
        await e.schedule(i)
    assert lab.get(e, i)["status"] == "CANCELLED"
    staged.assert_not_called()
    assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()


@pytest.mark.parametrize("expire", [False, True])
def test_http_control_yields_and_rechecks_session(e, expire):
    asyncio.run(asyncio.wait_for(http_control(e, expire), 5))


async def http_control(e, expire):
    from worker.center import Access

    from .test_rag_reports import client, pair

    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        seen = asyncio.Event()
        allowed = Access.check
        checks = []

        def observe(self, request, write=False):
            entry = allowed(self, request, write)
            if write:
                checks.append(entry)
                seen.set()
            return entry

        with patch.object(Access, "check", new=observe), writer(e) as db:
            db.execute("BEGIN IMMEDIATE")
            action = asyncio.create_task(
                c.post("/api/lab/demo", json={"action": "pause", "id": i})
            )
            await asyncio.wait_for(seen.wait(), 1)
            await asyncio.sleep(0.015)
            assert (
                not e.db.in_transaction
                and not action.done()
                and lab.get(e, i)["status"] == "QUEUED"
            )
            if expire:
                checks[0]["expires"] = 0
            db.rollback()
            result = await asyncio.wait_for(action, 1)
        assert result.status_code == (401 if expire else 200)
        assert lab.get(e, i)["status"] == ("QUEUED" if expire else "PAUSED")

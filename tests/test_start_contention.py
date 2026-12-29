"""Admission under WAL contention. All repositories and jobs are temporary."""

import asyncio
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import ipc, runtime
from worker import lab_jobs as lab
from worker import lab_registry as reg
from worker import lab_workloads as hw
from worker.center import Access
from worker.store import WriterBusy

from .start_contention import CASES, probe
from .test_lab_jobs import change, queued
from .test_lease_contention import writer
from .test_rag_reports import client, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


@host
@pytest.mark.parametrize("case", CASES)
def test_admission_under_short_contention(e, case):
    with writer(e) as db:
        data = asyncio.run(asyncio.wait_for(probe(e, db, case), 10))
    assert data["outcome"] == {
        "start": "200",
        "revoke": "200",
        "web": "200",
        "epoch": "COMPLETED",
    }.get(case, "checked")
    assert data["timer_ms"] < 500 and data["reservations"] == 0
    assert data["spawns"] == int(case not in ("start", "revoke"))
    assert (
        data["test_started"]
        == data["test_completed"]
        == int(case in ("claimed", "unit", "rpc", "web"))
    )
    if case == "rpc":
        assert (
            e.db.execute("SELECT n FROM counters WHERE name='mcp_calls'").fetchone()[0]
            == 1
        )
    if case == "start":
        assert (
            e.db.execute(
                "SELECT count(*) FROM lab_runs WHERE status='QUEUED'"
            ).fetchone()[0]
            == 2
        )
    if case == "revoke":
        assert (
            e.db.execute(
                "SELECT json_extract(body,'$.status') FROM lab_objects WHERE kind='dataset'"
            ).fetchone()[0]
            == "REVOKED"
        )


@run
async def test_two_http_launches_dedup_at_commit(e):
    with patch.object(lab, "can_train", return_value=True):
        _, req = queued(e)
        e.daemon = True
        launched = []

        def start(i):
            assert not e.db.in_transaction and lab.get(e, i)["status"] == "QUEUED"
            launched.append(i)

        with writer(e) as db, patch.object(e, "start", new=start):
            async with client(e) as c:
                c.headers["x-csrf"] = await pair(e, c, "control")
                body = req.model_dump() | {"request_id": "2" * 32}
                db.execute("BEGIN IMMEDIATE")
                jobs = [
                    asyncio.create_task(c.post("/api/lab/demo", json=body))
                    for _ in range(2)
                ]
                await asyncio.sleep(0.035)
                assert all(not job.done() for job in jobs) and not launched
                db.rollback()
                results = await asyncio.gather(*jobs)
                assert len(launched) == 1
                assert all(
                    res.status_code == 200 and res.json() == {"id": launched[0]}
                    for res in results
                )
                conflict = await c.post("/api/lab/demo", json=body | {"seed": 77})
                assert conflict.status_code == 409 and len(launched) == 1
                assert e.db.execute("SELECT count(*) FROM lab_runs").fetchone()[0] == 2


@pytest.mark.parametrize(
    "case", ("session", "revoke", "archive", "timeout", "cancel", "expired_revoke")
)
def test_changed_admission_refuses_without_side_effects(e, case):
    asyncio.run(asyncio.wait_for(denied(e, case), 5))


async def denied(e, case):
    with patch.object(lab, "can_train", return_value=True):
        _, req = queued(e)
        body = req.model_dump() | {"request_id": "2" * 32}
        if case == "expired_revoke":
            body = {
                "action": "revoke",
                "dataset": req.dataset,
                "version": req.version,
                "digest": req.digest,
            }
        async with client(e) as c:
            c.headers["x-csrf"] = await pair(e, c, "control")
            checks = []
            original = Access.check

            def watch(self, *args, **kw):
                entry = original(self, *args, **kw)
                checks.append(entry)
                return entry

            if case == "timeout":
                e.db.execute("PRAGMA busy_timeout=85")
            with writer(e) as db, patch.object(Access, "check", new=watch):
                db.execute("BEGIN IMMEDIATE")
                action = asyncio.create_task(c.post("/api/lab/demo", json=body))
                await asyncio.sleep(0.035)
                assert checks and not action.done() and not e.db.in_transaction
                if case == "timeout":
                    assert (await asyncio.wait_for(action, 1)).status_code == 503
                elif case == "cancel":
                    action.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await action
                else:
                    db.rollback()
                    if case in ("session", "expired_revoke"):
                        checks[0]["expires"] = 0
                    elif case == "revoke":
                        reg.revoke(e, "demo", req.dataset, req.version, req.digest)
                    elif case == "archive":
                        e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
                    result = await asyncio.wait_for(action, 1)
                    assert result.status_code == (
                        401 if case in ("session", "expired_revoke") else 409
                    )
                db.rollback()
            assert e.db.execute("SELECT count(*) FROM lab_runs").fetchone()[0] == 1
            if case == "expired_revoke":
                assert (
                    reg.fetch(
                        e, reg.scope(e, "demo"), "dataset", req.dataset, req.version
                    )["status"]
                    == "READY"
                )


@run
async def test_scheduler_preserves_control_while_acquiring(e):
    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
        slot = e.slot

        @contextmanager
        def overtake(*args, **kw):
            with slot(*args, **kw):
                change(e, i, "cancel")
                yield

        with (
            patch.object(e, "slot", new=overtake),
            patch.object(lab, "execute", side_effect=AssertionError) as execute,
        ):
            await e.schedule(i)
            execute.assert_not_called()
        assert (
            lab.get(e, i)["status"] == "CANCELLED"
            and not e.db.execute("SELECT 1 FROM lab_leases").fetchone()
        )


@host
@pytest.mark.parametrize(
    "case",
    ("changed", "timeout", "cancel", "snapshot", "revoke", "pause", "replacement"),
)
def test_unit_registration_guards(e, case):
    asyncio.run(asyncio.wait_for(check_unit(e, case), 10))


async def check_unit(e, case):
    train = case in ("revoke", "pause", "replacement")
    if train:
        i, req = queued(e, epochs=1)
    else:
        with patch.object(runtime, "invoke", new=fix):
            item = await submit(e, paths=["app.py"])
        i = item["task_id"]
        pages(e, i)
    if case == "timeout":
        e.db.execute("PRAGMA busy_timeout=85")
    ready = asyncio.Event()
    real = runtime.run
    with writer(e) as db:

        async def hold(*args, **kwargs):
            db.execute("BEGIN IMMEDIATE")
            ready.set()
            return await real(*args, **kwargs)

        with (
            patch.object(runtime, "run", new=hold),
            patch.object(
                asyncio, "create_subprocess_exec", side_effect=AssertionError
            ) as spawn,
        ):
            action = asyncio.create_task(e.schedule(i) if train else e.test(i))
            await asyncio.wait_for(ready.wait(), 2)
            await asyncio.sleep(0.015)
            assert not action.done() and not e.db.in_transaction
            if case == "timeout":
                with pytest.raises(WriterBusy):
                    await action
            elif case == "cancel":
                action.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await action
            else:
                db.rollback()
                if case == "revoke":
                    reg.revoke(e, "demo", req.dataset, req.version, req.digest)
                elif case == "replacement":
                    e.db.execute("UPDATE lab_leases SET acquired=acquired+1")
                elif case == "pause":
                    change(e, i, "pause")
                elif case == "snapshot":
                    (e.folder(i) / (item["result_revision"] + ".json")).write_text("{}")
                elif case == "changed":
                    e.cfg.default_mode = "SAFE"
                if train:
                    await action
                else:
                    with pytest.raises(ValueError):
                        await action
            spawn.assert_not_called()
        db.rollback()
    assert not e.db.execute("SELECT 1 FROM units").fetchone()
    if train:
        job = lab.get(e, i)
        assert not job["epoch"] and not reg.entries(e, job["scope"], "model")
        assert (
            job["status"]
            == {"pause": "PAUSED", "revoke": "FAILED", "replacement": "RUNNING"}[case]
        )
        assert bool(e.db.execute("SELECT 1 FROM lab_leases").fetchone()) == (
            case == "replacement"
        )
    else:
        await hw.reconcile(e)
        t = e.task(i)
        assert (
            not hw.occupied(e)
            and not t["tested"]
            and not t["approval"]
            and not t["tests"]
        )
        if case == "snapshot":
            assert not t["cursor"] and not t["reviewed"]


@host
@run
async def test_rpc_access_changed_before_registration(e):
    e.daemon = True
    with patch.object(runtime, "invoke", new=fix):
        item = await submit(e, paths=["app.py"])
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp,
        patch.object(ipc, "address", return_value=Path(tmp) / "s"),
        patch.object(Path, "cwd", return_value=e.cwd),
        writer(e) as db,
    ):
        async with await ipc.listen(e, ipc.address(), reload=False):
            db.execute("BEGIN IMMEDIATE")
            with patch.object(
                runtime, "offline", side_effect=AssertionError
            ) as offline:
                action = asyncio.create_task(
                    ipc.call("kimi_test", {"task_id": item["task_id"]})
                )
                await asyncio.sleep(0.04)
                assert not action.done() and not e.db.in_transaction
                e.cfg.allowed_projects["demo"].providers = ["kimi"]
                db.rollback()
                with pytest.raises(ValueError):
                    await action
                offline.assert_not_called()
    assert not e.task(item["task_id"])["tested"]


@host
@run
async def test_commit_just_before_uncontended_unit_insert(e):
    from worker.engine import Engine

    i, req = queued(e, epochs=1)
    other = Engine(e.cfg, e.cwd)
    original = runtime.run

    async def revoke_and_release(*args, **kwargs):
        reg.revoke(other, "demo", req.dataset, req.version, req.digest)
        assert not other.db.in_transaction
        return await original(*args, **kwargs)

    try:
        with (
            patch.object(runtime, "run", new=revoke_and_release),
            patch.object(
                asyncio, "create_subprocess_exec", side_effect=AssertionError
            ) as spawn,
        ):
            await e.schedule(i)
            spawn.assert_not_called()
        assert lab.get(e, i)["status"] == "FAILED"
        assert not e.db.execute("SELECT 1 FROM units").fetchone()
        assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()
    finally:
        other.db.close()


@host
@run
async def test_interrupted_launcher_remains_fenced_until_verified(e):
    with patch.object(runtime, "invoke", new=fix):
        item = await submit(e, paths=["app.py"])
    i = item["task_id"]
    waiting = asyncio.Event()

    async def suspended(*args, **kwargs):
        assert args[0] == "/usr/bin/systemd-run" and not e.db.in_transaction
        assert e.db.execute("SELECT task FROM units").fetchone()[0] == i
        waiting.set()
        await asyncio.Event().wait()

    with patch.object(asyncio, "create_subprocess_exec", new=suspended):
        op = asyncio.create_task(e.test(i))
        await asyncio.wait_for(waiting.wait(), 2)
        op.cancel()
        with pytest.raises(asyncio.CancelledError):
            await op
    assert not e.providers.stopped(item) and hw.occupied(e)
    with patch.object(hw, "inactive", return_value=False):
        await hw.reconcile(e)
        assert not e.providers.stopped(item) and hw.occupied(e)
    with patch.object(hw, "inactive", return_value=True):
        await hw.reconcile(e)
        assert e.providers.stopped(item) and not hw.occupied(e)
    assert not e.task(i)["tested"] and not e.task(i)["approval"]


@host
@run
async def test_cli_client_leaving_project_while_waiting(e):
    import os

    e.daemon = True
    with patch.object(runtime, "invoke", new=fix):
        item = await submit(e, paths=["app.py"])
    cwd = Path(f"/proc/{os.getpid()}/cwd")
    resolve = Path.resolve
    observed = asyncio.Event()
    left = False

    def controlled(path, *args, **kwargs):
        if path == cwd:
            observed.set()
            return e.cwd.parent if left else e.cwd
        return resolve(path, *args, **kwargs)

    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp,
        patch.object(ipc, "address", return_value=Path(tmp) / "s"),
        patch.object(Path, "cwd", return_value=e.cwd),
        patch.object(Path, "resolve", new=controlled),
        writer(e) as db,
    ):
        async with await ipc.listen(e, ipc.address(), reload=False):
            db.execute("BEGIN IMMEDIATE")
            with patch.object(
                runtime, "offline", side_effect=AssertionError
            ) as offline:
                action = asyncio.create_task(
                    ipc.call("agent", {"action": "test", "task_id": item["task_id"]})
                )
                await asyncio.wait_for(observed.wait(), 1)
                await asyncio.sleep(0.035)
                assert not action.done() and not e.db.in_transaction
                left = True
                db.rollback()
                with pytest.raises(ValueError):
                    await action
                offline.assert_not_called()
    assert not e.task(item["task_id"])["tested"]


@host
@run
async def test_after_notification_expired_control_cannot_read_verdict(e):
    with patch.object(runtime, "invoke", new=fix):
        item = await submit(e, paths=["app.py"])
    i = item["task_id"]
    body = {
        "action": "test",
        "task_id": i,
        "expected_revision": item["result_revision"],
        "expected_updated": item["updated"],
    }
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        check = Access.check
        notify = e.notify_test
        sessions = []

        def watch(self, *args, **kwargs):
            entry = check(self, *args, **kwargs)
            sessions.append(entry)
            return entry

        async def expire(*args, **kwargs):
            await notify(*args, **kwargs)
            sessions[-1]["expires"] = 0

        with (
            patch.object(Access, "check", new=watch),
            patch.object(e, "notify_test", new=expire),
        ):
            response = await c.post("/api/providers", json=body)
        assert response.status_code == 401 and "exit" not in response.text
        assert (
            e.task(i)["tested"] == item["result_revision"] and not e.task(i)["approval"]
        )


@host
@run
async def test_evaluation_contention_before_snapshot_has_no_dispatch(e):
    from worker import lab_evaluation as ev

    from .test_lab_evaluation import sample, stage, who

    e.register(e.cwd, "demo")
    args, _ = await stage(e)
    raw = sample(e)
    check = ev.check_revision
    with writer(e) as db:

        async def after_head(*a, **kw):
            ns = await check(*a, **kw)
            db.execute("BEGIN IMMEDIATE")
            return ns

        with (
            patch.object(ev, "check_revision", new=after_head),
            patch.object(ev, "execute", side_effect=AssertionError) as dispatch,
            pytest.raises(hw.Busy),
        ):
            await ev.run(*args, *who, raw, shadow=True)
        dispatch.assert_not_called()
        assert db.in_transaction and not e.db.in_transaction and not hw.occupied(e)
        db.rollback()

"""Mode RPCs are never replayed to repair a failed SQLite receipt."""

import asyncio
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from worker import center, strata
from worker import strata_lease as lease
from worker import strata_mode as sm
from worker.engine import Engine
from worker.policy import ROOT, load
from worker.runtime import Failure

from .test_sqlite_full import full
from .test_strata_mode import change, make, status
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@contextmanager
def pressure(e, state):
    with full(e, "0") as size:
        e.db.execute(f"""CREATE TEMP TRIGGER fail_mode BEFORE INSERT ON events
            WHEN NEW.event_type='STRATA_MODE'
              AND json_extract(NEW.sanitized_payload, '$.state')='{state}'
            BEGIN INSERT INTO pressure VALUES(zeroblob({size})); END""")
        try:
            yield
        finally:
            e.db.execute("DROP TRIGGER fail_mode")


def states(e):
    return [
        r[0]
        for r in e.db.execute("""SELECT json_extract(sanitized_payload, '$.state')
          FROM events WHERE source='control' AND event_type='STRATA_MODE' ORDER BY event_id""")
    ]


def committed(node, state):
    e = node.e
    assert node.op == e.providers.read("strata-operation") == node.submit(change())
    assert node.op["state"] == state == states(e)[-1]
    assert not e.db.in_transaction and node.running is None
    if state in sm.LIVE | {"UNCERTAIN"}:
        assert node.blocked
        with (
            pytest.raises(Failure, match="mode_blocked"),
            lease.Attempt(e, "demo", None).own(),
        ):
            pytest.fail("inference admitted")
    else:
        assert not node.blocked


@contextmanager
def controller(node, fail=None):
    calls = []

    async def exchange(action, op):
        assert op == change().operation_id
        calls.append(action)
        if action == fail:
            raise sm.Refused("barrier_unknown")

    async def command(action):
        assert action == "status"
        if "switch" in calls:
            return status(mode="gaming", manual=True, loaded=False)
        return status()

    with (
        patch.object(sm, "command", side_effect=command),
        patch.object(node.gate, "exchange", side_effect=exchange),
    ):
        yield calls


@run
async def test_reservation_and_api(e):
    node = make(e)
    async with httpx.AsyncClient(
        base_url=center.ORIGIN,
        headers={"Origin": center.ORIGIN},
        transport=httpx.ASGITransport(app=center.app_for(e)),
    ) as c:
        code = (await c.post("/api/session", json={})).json()["code"]
        e.pair({"code": code, "role": "control"})
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        path = "/api/providers/strata/mode"
        other = Engine(e.cfg, e.cwd, existing=True)
        with controller(node) as calls:
            for ctx in (pressure(e, "BARRIER"), other.transaction()):
                with ctx:
                    start = time.monotonic()
                    response = await c.post(path, json=change().model_dump())
                    assert (
                        response.status_code == 503
                        and "sqlite" not in response.text.lower()
                    )
                    assert time.monotonic() - start < 1
                await node.poll(True)
                assert not node.blocked and not node.op and not calls and not states(e)
                assert not e.db.execute("SELECT * FROM strata_operations").fetchone()
            assert (await c.post(path, json=change().model_dump())).status_code == 202
            if node.running:
                await node.running
            committed(node, "COMPLETED")
            assert calls.count("switch") == 1
            with other.transaction():
                start = time.monotonic()
                response = await c.post(path, json=change(mode="ai").model_dump())
                assert response.status_code == 409 and time.monotonic() - start < 1
        other.db.close()


@pytest.mark.parametrize(
    ("stage", "expected", "actions"),
    [
        ("DRAIN", "REFUSED", ["hold", "release"]),
        ("SWITCH", "REFUSED", ["hold", "check", "release"]),
        ("VERIFY", "UNCERTAIN", ["hold", "check", "switch"]),
    ],
)
def test_intermediate_write_failure(e, stage, expected, actions):
    async def scenario():
        node = make(e)
        with controller(node) as calls, pressure(e, stage):
            node.submit(change())
            await node.running
            committed(node, expected)
            assert stage not in states(e)
            assert node.op["reason"] == "storage_busy"
            assert calls == actions

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("final", "last", "fail"),
    [
        ("COMPLETED", "VERIFY", None),
        ("UNCERTAIN", "SWITCH", "switch"),
        ("UNCERTAIN", "VERIFY", "release"),
        ("UNCERTAIN", "BARRIER", "hold"),
        ("REFUSED", "BARRIER", None),
    ],
)
def test_defer_terminal_receipt(e, final, last, fail):
    async def scenario():
        node = make(e)
        with controller(node, fail) as calls:
            with pressure(e, final):
                if final == "REFUSED":
                    node.error = "offline"
                node.submit(change())
                await node.running
                committed(node, last)
                assert node.projection()["receipt_pending"]
                before = calls.copy()
                await node.poll(True)
                committed(node, last)
            await node.poll()
            await node.poll(True)
            committed(node, final)
            assert not node.projection()["receipt_pending"]
            assert (
                states(e).count(final) == 1
                and calls == before
                and calls.count("switch") <= 1
            )

    asyncio.run(scenario())


@run
async def test_cancel_during_release(e):
    node = make(e)
    started = asyncio.Event()
    calls = []

    async def exchange(action, op):
        calls.append(action)
        if action == "release":
            started.set()
            await asyncio.Future()

    with (
        patch.object(
            sm,
            "command",
            side_effect=lambda _: (
                status(mode="gaming", manual=True, loaded=False)
                if "switch" in calls
                else status()
            ),
        ),
        patch.object(node.gate, "exchange", side_effect=exchange),
    ):
        node.submit(change())
        await asyncio.wait_for(started.wait(), 2)
        await node.close()
        committed(node, "UNCERTAIN")
        assert node.op["reason"] == "release_unknown"
        assert calls == ["hold", "check", "switch", "release"]


@run
async def test_restart_after_failed_close(e):
    node = make(e)
    with controller(node) as calls:
        with pressure(e, "REFUSED"):
            node.submit(change())
            await node.close()
            assert not calls and node.blocked and not node.running
        other = Engine(e.cfg, e.cwd, existing=True)
        new = make(other)
        with (
            pressure(other, "UNCERTAIN"),
            patch.object(sm, "command", side_effect=sm.Refused("offline")),
        ):
            await new.poll()
            committed(new, "BARRIER")
        await new.poll()
        committed(new, "UNCERTAIN")
        assert states(e) == ["BARRIER", "UNCERTAIN"] and not calls
        other.db.close()


@run
async def test_live_owner_and_busy_writer(e):
    node = make(e)
    other = Engine(e.cfg, e.cwd, existing=True)
    ready = asyncio.Event()
    go = asyncio.Event()
    calls = []

    async def exchange(action, op):
        calls.append(action)
        if action == "check":
            ready.set()
            await go.wait()

    with (
        patch.object(
            sm,
            "command",
            side_effect=lambda _: (
                status(mode="gaming", manual=True, loaded=False)
                if "switch" in calls
                else status()
            ),
        ),
        patch.object(node.gate, "exchange", side_effect=exchange),
    ):
        node.submit(change())
        await asyncio.wait_for(ready.wait(), 2)
        observer = make(other)
        await observer.poll(True)
        assert states(e) == ["BARRIER", "DRAIN"]
        timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
        with other.transaction():
            start = time.monotonic()
            go.set()
            await node.running
            assert time.monotonic() - start < 1 and not node.running and node.blocked
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
        await observer.poll(True)
        assert states(e) == ["BARRIER", "DRAIN"]
        await node.poll()
        committed(node, "REFUSED")
        await observer.poll(True)
        committed(observer, "REFUSED")
        assert calls == ["hold", "check", "release"]
        other.db.close()


@run
async def test_monitor_with_disabled_remote(e):
    node = make(e)
    with controller(node) as calls:
        with pressure(e, "COMPLETED"):
            node.submit(change())
            await node.running
        e.cfg.strata.enabled = False
        with (
            patch.object(sm, "command", side_effect=AssertionError),
            patch.object(strata, "MONITOR_INTERVAL", 0.01),
        ):
            task = asyncio.create_task(strata.monitor(e))
            try:
                async with asyncio.timeout(2):
                    while node.blocked:
                        await asyncio.sleep(0.01)
                assert not task.done()
                committed(node, "COMPLETED")
                assert calls.count("switch") == 1
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


def _crash_child(root, cwd):
    cfg = load(ROOT / "config.example.toml")
    cfg.workspace_root = root
    cfg.allowed_projects["demo"].path = cwd
    e = Engine(cfg, Path(cwd), existing=True)
    node = make(e)
    emit = e.emit

    def stop(kind, **kwargs):
        result = emit(kind, **kwargs)
        if kind == "STRATA_MODE" and kwargs["payload"]["state"] == "COMPLETED":
            assert e.db.in_transaction and calls == [
                "hold",
                "check",
                "switch",
                "release",
            ]
            print("uncommitted", flush=True)
            signal.pause()
        return result

    e.emit = stop

    async def execute():
        node.submit(change())
        await node.running

    with controller(node) as calls:
        asyncio.run(execute())


@run
async def test_crash_inside_completion_transaction(e):
    """Stop a disposable owner after RELEASE but before COMMIT. No RPC on restart."""
    make(e)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import sys; sys.path.insert(0,sys.argv[1]); "
        "from tests.test_strata_mode_recovery import _crash_child; "
        "_crash_child(*sys.argv[2:])",
        str(Path(__file__).resolve().parents[1]),
        str(e.root),
        str(e.cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert await asyncio.wait_for(process.stdout.readline(), 8) == b"uncommitted\n"
        assert states(e) == ["BARRIER", "DRAIN", "SWITCH", "VERIFY"]
        with pytest.raises(ValueError, match="busy"), e.lock("strata-mode"):
            pytest.fail("live owner lost lock")
        observer = make(e)
        with patch.object(sm, "command", return_value=status()):
            await observer.poll()
        assert observer.blocked and observer.op["state"] == "VERIFY"
        assert not observer.projection()["receipt_pending"]
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        new = make(other)
        with controller(new) as calls:
            await new.poll()
            committed(new, "UNCERTAIN")
            assert not calls and states(e) == [
                "BARRIER",
                "DRAIN",
                "SWITCH",
                "VERIFY",
                "UNCERTAIN",
            ]
        assert other.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        other.db.close()


@run
async def test_offline_restore_preserves_mode_fences(e):
    from worker import lab_backup
    from worker.store import Store

    # A backup taken before the controller installation lacks these receipts.
    target = e.cfg.model_copy(update={"workspace_root": str(e.root / "restored")})
    old = Store(target)
    e.db.backup(old.db)
    # Older stores created this table lazily on the first controller use.
    old.db.execute("DROP TABLE strata_operations")
    old.db.close()
    old = Store(target)
    node = make(e)
    with controller(node) as calls:
        node.submit(change())
        with pytest.raises(ValueError, match="reconcile"):
            lab_backup.restrict_restored(e, old)
        await node.running
        committed(node, "COMPLETED")
        e.db.execute(
            "INSERT INTO gpu_barrier VALUES(?,?,?,?,?,1)",
            ("6" * 32, change().operation_id, "gaming", "7" * 32, "laptop"),
        )
        lab_backup.restrict_restored(e, old)
        lab_backup.restrict_restored(e, old)
        assert (
            old.db.execute(
                "SELECT released FROM gpu_barrier WHERE ticket=?", ("6" * 32,)
            ).fetchone()[0]
            == 1
        )
        old.db.close()
        restored = Engine(target, e.cwd, existing=True)
        assert restored.providers.read("strata-controller")["installed"]
        renewed = make(restored)
        assert renewed.submit(change()) == node.op and renewed.running is None
        assert renewed.op == node.op and calls.count("switch") == 1
        # Do not fabricate control events in an earlier backup.
        assert not states(restored)
        restored.db.close()


@run
async def test_no_restore_over_uncertain_mode(e):
    from worker import lab_backup
    from worker.store import Store

    old = Store(e.cfg.model_copy(update={"workspace_root": str(e.root / "old")}))
    node = make(e)
    with controller(node, fail="switch"):
        node.submit(change())
        await node.running
        committed(node, "UNCERTAIN")
        for a, b in [(old, e), (e, old)]:
            with pytest.raises(ValueError, match="reconcile"):
                lab_backup.restrict_restored(a, b)
        assert node.blocked and states(e)[-1] == "UNCERTAIN"
    old.db.close()


@run
async def test_conflicting_restore_is_atomic(e):
    from worker import lab_backup
    from worker.store import Store

    old = Store(e.cfg.model_copy(update={"workspace_root": str(e.root / "old")}))
    node = make(e)
    with controller(node):
        node.submit(change())
        await node.running
    for db, mode in [(e.db, "gaming"), (old.db, "ai")]:
        db.execute(
            "INSERT INTO gpu_barrier VALUES(?,?,?,?,?,1)",
            ("6" * 32, change().operation_id, mode, "7" * 32, "laptop"),
        )
    with pytest.raises(ValueError, match="conflicting Strata history"):
        lab_backup.restrict_restored(e, old)
    assert (
        not old.db.in_transaction
        and not old.db.execute("SELECT id FROM strata_operations").fetchone()
    )
    assert old.db.execute("SELECT target FROM gpu_barrier").fetchone()[0] == "ai"
    committed(node, "COMPLETED")
    old.db.close()


@run
async def test_monitor_retries_only_receipt_while_full_and_offline(e):
    node = make(e)
    observed = asyncio.Event()

    async def offline(action):
        assert action == "status"
        observed.set()
        raise sm.Refused("offline")

    with (
        patch.object(strata, "MONITOR_INTERVAL", 0.02),
        patch.object(sm, "command", side_effect=offline),
        patch.object(node.gate, "exchange", side_effect=AssertionError) as rpc,
    ):
        node.record("BARRIER", request=change())
        with pressure(e, "UNCERTAIN"):
            task = asyncio.create_task(strata.monitor(e))
            try:
                await asyncio.wait_for(observed.wait(), 2)
                assert (
                    not task.done()
                    and node.blocked
                    and node.projection()["receipt_pending"]
                )
                committed(node, "BARRIER")
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
        try:
            async with asyncio.timeout(2):
                while node.op["state"] != "UNCERTAIN":
                    await asyncio.sleep(0.01)
            assert not task.done()
            committed(node, "UNCERTAIN")
            rpc.assert_not_awaited()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@run
async def test_last_receipt_must_match_exactly(e):
    from worker import lab_backup

    node = make(e)
    with controller(node):
        node.submit(change())
        await node.running
    lab_backup.require_idle(e)
    for altered in ({"reason": "interrupted"}, {"updated": node.op["updated"] + 1}):
        e.providers.save("strata-operation", **(node.op | altered))
        with pytest.raises(ValueError, match="reconcile Strata mode"):
            lab_backup.require_idle(e)

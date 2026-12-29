"""Crashes at real worker dispatch boundaries. Disposable WAL, Git and local peers only."""

import asyncio
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from worker import delivery, strata
from worker import strata_fence as fence
from worker import strata_lease as lease
from worker import strata_mode as sm
from worker.engine import Engine
from worker.policy import ROOT, load

from .test_sqlite_full import events, full
from .test_strata_lease import Peer
from .test_strata_mode import make
from .test_strata_recovery import lost_socket, setup_node, submit_read
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


def queued(e, depends_on=None):
    with patch.object(e, "start"):
        return e.submit(
            job(
                kind="analyze",
                provider="strata",
                role="researcher",
                paths=["app.py"],
                depends_on=depends_on or [],
            )
        )["task_id"]


def _crash_child(root, cwd, key, stage):
    cfg = load(ROOT / "config.example.toml")
    cfg.workspace_root = root
    cfg.allowed_projects["demo"].path = cwd
    e = Engine(cfg, Path(cwd), existing=True)
    node = make(e)
    peer = Peer(node, fence.Fence(e.root / "remote"))

    def handle(req):
        if req.url.path == stage:
            assert e.get(key)["status"] == "RUNNING"
            if stage == strata.CHAT:
                peer.gate.begin(req.headers[fence.HEADER])
                assert lease.current(e)["phase"] == "SENDING"
            else:
                assert not lease.current(e)
            os._exit(47)
        assert req.method == "GET"
        return peer.http(req)

    node.adapter.client.transport = httpx.MockTransport(handle)
    with patch.object(sm, "command", side_effect=peer.command):
        asyncio.run(e.schedule(key))


async def crash(e, key, stage):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import sys; sys.path.insert(0,sys.argv[1]); "
        "from tests.test_strata_queue_recovery import _crash_child; _crash_child(*sys.argv[2:])",
        str(Path(__file__).resolve().parents[1]),
        str(e.root),
        str(e.cwd),
        key,
        stage,
        stdin=asyncio.subprocess.DEVNULL,
    )
    try:
        assert await asyncio.wait_for(process.wait(), 12) == 47
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@run
async def test_crash_in_health_get_resumes_same_job_then_dependent(e):
    _, peer = setup_node(e)
    key = queued(e)
    child = queued(e, [key])
    await crash(e, key, "/health")
    saved = e.get(key)
    assert delivery.status(saved)["delivery"] == "PREPARED"
    assert saved["result_revision"] and not lease.current(e)
    other = Engine(e.cfg, e.cwd, existing=True)
    other.daemon = True
    node = make(other)
    fresh = Peer(node, fence.Fence(peer.gate.root))
    posts = []

    def record(req):
        if req.url.path == strata.CHAT:
            current = lease.current(other)
            owner = current["task"]
            assert current["phase"] == "SENDING"
            assert delivery.status(other.get(owner))["delivery"] == "MAY_HAVE_SENT"
            if owner == child:
                assert other.get(key)["status"] == "COMPLETED"
            posts.append(owner)
        return fresh.http(req)

    node.adapter.client.transport = httpx.MockTransport(record)
    try:
        with patch.object(sm, "command", side_effect=fresh.command):
            await other.recover()
            await other.recover()
            task = other.get(key)
            assert (
                task["status"] == "WAITING_FOR_PROVIDER"
                and task["reason"] == "interrupted"
            )
            assert not delivery.ambiguous(task) and not posts
            assert task["result_revision"] == saved["result_revision"]
            assert other.providers.pool(node.adapter)["state"] == "CLOSED"
            other.providers.tick()
            await asyncio.wait_for(other.live[key], 8)
            other.providers.tick()
            if child in other.live:
                await asyncio.wait_for(other.live[child], 8)
            assert other.get(child)["status"] == "COMPLETED"
            assert posts == [key, child]
            assert len(other.all()) == 2 and not lease.current(other)
            assert [delivery.mark(a) for a in other.get(key)["attempts"]] == [
                "PREPARED",
                "RETURNED",
            ]
            assert not other.get(key)["approval"]
    finally:
        await other.close()
        other.db.close()


@run
async def test_crash_post_never_replayed_after_peer_and_queue_recover(e):
    _, peer = setup_node(e)
    key = queued(e)
    await crash(e, key, strata.CHAT)
    row = lease.current(e)
    assert row["phase"] == "SENDING" and row["task"] == key
    other = Engine(e.cfg, e.cwd, existing=True)
    node = make(other)
    fresh = Peer(node, fence.Fence(peer.gate.root))
    try:
        with patch.object(sm, "command", side_effect=fresh.command):
            await other.recover()
            assert lease.current(other)["phase"] == "VERIFYING"
            assert delivery.ambiguous(other.get(key))
            fresh.gate.complete(row["generation"])
            await strata.reconcile(other, node.adapter)
            assert not lease.current(other)
            other.providers.tick()
            assert key not in other.live and not fresh.posts
            assert not other.get(key).get("approval")
    finally:
        await other.close()
        other.db.close()


@run
async def test_socket_lost_during_full_publish_detaches_job_without_releasing_node(e):
    adapter, peer = setup_node(e)
    async with lost_socket(adapter, peer, strata.CHAT):
        with full(e, "json_extract(NEW.body,'$.status')='WAITING_FOR_PROVIDER'"):
            task = await submit_read(e)
            key = task["task_id"]
            assert key in e.unsent and not e.live and task["status"] == "RUNNING"
            assert lease.current(e)["phase"] == "VERIFYING"
            e._retire_unsent()
            assert key in e.unsent
        e._retire_unsent()
        e._retire_unsent()
        task = e.get(key)
        assert key not in e.unsent and task["status"] == "WAITING_FOR_PROVIDER"
        assert task["reason"] == "uncertain" and delivery.ambiguous(task)
        assert (
            not e.providers.stopped(task) and lease.current(e)["phase"] == "VERIFYING"
        )
        assert events(e, key, "WAITING_FOR_PROVIDER") == 1
        e.providers.tick()
        assert key not in e.live and peer.posts == 1


@run
async def test_recover_respects_pending_cancel(e):
    a, _ = setup_node(e)
    key = queued(e)
    with ExitStack() as held:
        assert e._reserve(key, held)
        e.signal(key, "cancel")
    await e.recover()
    await e.recover()
    assert e.get(key)["status"] == "CANCELLED" and events(e, key, "TASK_CANCELLED") == 1
    assert e.providers.pool(a)["state"] == "CLOSED"
    assert not delivery.ambiguous(e.get(key))


def abandon(e):
    _, peer = setup_node(e)
    key = queued(e)
    with ExitStack() as held:
        assert e._reserve(key, held)
    return key, peer


@pytest.mark.parametrize(
    "reason",
    [
        "unmarked",
        "legacy",
        "wrong_provider",
        "dispatched",
        "unit",
        "foreign",
        "after_reply",
        "fence",
    ],
)
def test_any_conflict_disables_retry(e, reason):
    from worker import providers

    key, peer = abandon(e)
    t = e.get(key)
    assert lease.prepared(e, t)
    assert "assignment_event" not in providers.checkpoint(t)["execution_history"][-1]
    last = t["attempts"][-1]
    if reason == "unmarked":
        last.pop("delivery")
    if reason == "legacy":
        last.pop("assignment_event")
    if reason == "wrong_provider":
        last.update(provider="codex")
    if reason == "dispatched":
        last.update(delivery="MAY_HAVE_SENT")
    if reason == "unit":
        e.db.execute("INSERT INTO units VALUES('fixture',?,1)", (key,))
    if reason == "foreign":
        e.db.execute(
            "UPDATE events SET project_id='other' WHERE event_id=?",
            (last["assignment_event"],),
        )
    if reason == "after_reply":
        delivery.reply(e, t, last["at"] + 1)
    if reason == "fence":
        with lease.Attempt(e, "demo", key).own() as owner:
            owner.sending("b" * 32)
    e.save(t)
    asyncio.run(e.recover())
    recovered = e.get(key)
    assert delivery.ambiguous(recovered) and recovered["reason"] == "uncertain"
    assert not e.providers.choose(recovered)[0] and not peer.posts
    assert not recovered["approval"]


@pytest.mark.parametrize("cancel", [False, True])
def test_atomic_recovery_when_sqlite_is_full(e, cancel):
    key, peer = abandon(e)
    t = e.get(key)
    t["attempts"][-1].update(delivery="MAY_HAVE_SENT")
    e.save(t)
    if cancel:
        e.signal(key, "cancel")
    with full(e, "json_extract(NEW.body,'$.status')<>'RUNNING'"):
        asyncio.run(e.recover())
        assert key in e.strata_recovery
        assert e.get(key)["status"] == "RUNNING"
        assert not e.providers.read("pool/strata").get("reason")
        assert not e.db.in_transaction
    lease.recover_jobs(e)
    recovered = e.get(key)
    assert not e.strata_recovery and delivery.ambiguous(recovered)
    assert recovered["status"] == ("CANCELLED" if cancel else "WAITING_FOR_PROVIDER")
    assert e.providers.read("pool/strata")["reason"] == "uncertain"
    assert not peer.posts


@run
async def test_busy_recovery_rechecks_ownership_and_respects_authorization(e):
    from worker import providers

    key, peer = abandon(e)
    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        make(other)
        with e.lock(key):
            await other.recover()
            assert key in other.strata_recovery and e.get(key)["status"] == "RUNNING"
            claim = e.get(key)
            e.providers.waiting(claim, "uncertain")
        lease.recover_jobs(other)
        assert not other.strata_recovery and delivery.ambiguous(e.get(key))
        assert events(e, key, providers.WAIT) == 1
        key = queued(e)
        with ExitStack() as held:
            assert e._reserve(key, held)
        with e.transaction():
            await other.recover()
            assert key in other.strata_recovery
        lease.recover_jobs(other)
        assert not other.strata_recovery and not delivery.ambiguous(other.get(key))
        other.cfg.allowed_projects["demo"].strata_readonly = False
        other.providers.tick()
        assert not other.live and not peer.posts
    finally:
        other.db.close()


@pytest.mark.parametrize("cancel", [True, False])
def test_shutdown_during_worker_health_get(e, cancel):
    async def scenario():
        adapter, peer = setup_node(e)
        entered = asyncio.Event()

        async def hold(req):
            assert req.method == "GET"
            entered.set()
            await asyncio.Event().wait()

        adapter.client.transport = httpx.MockTransport(hold)
        with patch.object(sm, "command", side_effect=peer.command):
            key = queued(e)
            e.start(key)
            await asyncio.wait_for(entered.wait(), 5)
            if cancel:
                e.cancel(key)
            await e.close()
        t = e.get(key)
        assert not delivery.ambiguous(t)
        assert t["status"] == ("CANCELLED" if cancel else "WAITING_FOR_PROVIDER")
        assert delivery.mark(t["attempts"][-1]) == "PREPARED"
        assert not lease.current(e) and e.providers.pool(adapter)["state"] == "CLOSED"
        assert not peer.posts

    asyncio.run(scenario())


@run
async def test_mode_change_during_admission_refuses_inference(e):
    from worker import dispatch

    a, peer = setup_node(e)
    original = dispatch.sending

    async def change(*args):
        await original(*args)
        a.node.status.update(mode="gaming", manual=True)

    with (
        patch.object(sm, "command", side_effect=peer.command),
        patch.object(dispatch, "sending", change),
    ):
        t = await submit_read(e)
    assert t["reason"] == "mode_blocked"
    assert not peer.posts and not lease.current(e)


@run
async def test_cancel_during_terminal_write_retains_remote_uncertainty(e):
    from contextlib import asynccontextmanager

    from worker import dispatch

    adapter, peer = setup_node(e)
    publishing = asyncio.Event()
    original = dispatch.publication

    @asynccontextmanager
    async def hold(*args, **kwargs):
        if kwargs.get("terminal"):
            publishing.set()
            await asyncio.Event().wait()
        async with original(*args, **kwargs) as row:
            yield row

    async with lost_socket(adapter, peer, strata.CHAT):
        with patch.object(dispatch, "publication", hold):
            key = queued(e)
            e.start(key)
            worker = e.live[key]
            await asyncio.wait_for(publishing.wait(), 6)
            assert lease.current(e)["phase"] == "VERIFYING"
            e.cancel(key)
            worker.cancel()
            await worker
        assert key in e.unsent
        e._retire_unsent()
        task = e.get(key)
        assert task["status"] == "CANCELLED" and key not in e.unsent
        assert delivery.mark(task["attempts"][-1]) == "UNKNOWN"
        assert lease.current(e)["phase"] == "VERIFYING"
        assert not e.providers.stopped(task) and peer.posts == 1


@pytest.mark.parametrize("sent", [False, True])
def test_busy_owner_saves_new_checkpoint_before_disappearing(e, sent):
    from worker import dispatch

    key, peer = abandon(e)
    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        make(other)
        with e.lock(key):
            asyncio.run(other.recover())
            assert key in other.strata_recovery
            t = e.get(key)
            stamp = t["updated"]
            if sent:
                asyncio.run(dispatch.sending(e, t))
            else:
                assert asyncio.run(e._publish_attempt(t, {}))
            assert t["updated"] != stamp
        lease.recover_jobs(other)
        t = other.get(key)
        assert not other.strata_recovery and t["status"] == "WAITING_FOR_PROVIDER"
        assert t["reason"] == ("uncertain" if sent else "interrupted")
        assert delivery.ambiguous(t) is sent and not peer.posts
    finally:
        other.db.close()


@run
async def test_standalone_monitor_retires_lost_post_after_both_writes_fail(e):
    adapter, peer = setup_node(e)
    async with lost_socket(adapter, peer, strata.CHAT):
        with full(
            e, "json_extract(NEW.body,'$.status')='WAITING_FOR_PROVIDER'"
        ) as size:
            e.db.execute(f"""CREATE TEMP TRIGGER fail_lease BEFORE INSERT ON main.events
                WHEN NEW.event_type='STRATA_LEASE_UNCERTAIN'
                BEGIN INSERT INTO pressure VALUES(zeroblob({size})); END""")
            try:
                task = await submit_read(e)
                key = task["task_id"]
                assert key in e.unsent and lease.current(e)["phase"] == "SENDING"
            finally:
                e.db.execute("DROP TRIGGER fail_lease")
        adapter.node.status.update(mode="gaming", manual=True)
        passed = asyncio.Event()
        tick = e.providers.tick

        def observe():
            tick()
            passed.set()

        with patch.object(e.providers, "tick", observe):
            monitor = asyncio.create_task(e._monitor_workers())
            try:
                await asyncio.wait_for(passed.wait(), 3)
            finally:
                monitor.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await monitor
        assert e.get(key)["status"] == "WAITING_FOR_PROVIDER"
        assert delivery.ambiguous(e.get(key)) and key not in e.unsent
        assert lease.current(e)["phase"] == "VERIFYING" and peer.posts == 1


@run
async def test_busy_recovery_rechecks_project_before_local_write(e):
    key, peer = abandon(e)
    with e.lock(key):
        await e.recover()
        assert key in e.strata_recovery
        task = e.get(key)
        task["root"] = str(e.root / "other")
        e.save(task)
    lease.recover_jobs(e)
    assert e.get(key) == task and not e.strata_recovery and not peer.posts

"""Remote inference ownership. Only disposable controllers, databases and sockets."""

import asyncio
import json
import subprocess
import sys
import time
from unittest.mock import patch

import httpx
import pytest

from worker import lab_api, lab_backup, provider_api, strata
from worker import strata_fence as fence
from worker import strata_lease as lease
from worker import strata_mode as sm
from worker.engine import Engine
from worker.runtime import Failure

from .test_strata import DUMMY, answer, tool
from .test_strata_mode import Inference, change, make, status
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


def test_node_owner_across_restart_and_clock_changes(tmp_path):
    p = tmp_path / "node"
    gate = fence.Fence.provision(p)
    first = gate.status("1" * 32)
    epoch = first["generation"]
    restored = fence.Fence(p)
    gate.begin(epoch)
    with patch.object(time, "time_ns", return_value=0):
        assert not restored.status("2" * 32)["idle"]
        with pytest.raises(ValueError):
            restored.begin(epoch)
    with pytest.raises(ValueError):
        restored.complete("a" * 32)
    restored.complete(epoch)
    with pytest.raises(ValueError):
        gate.begin(epoch)
    new = gate.status("3" * 32)
    gate.begin(new["generation"])
    with pytest.raises(ValueError):
        restored.complete(epoch)
    assert not restored.status("4" * 32)["idle"]
    with pytest.raises(FileExistsError):
        fence.Fence.provision(p)


def test_no_unsafe_node_state(tmp_path):
    root = tmp_path / "node"
    gate = fence.Fence.provision(root)
    with pytest.raises(ValueError):
        gate.status("malformed")
    link = tmp_path / "link"
    link.symlink_to(root)
    with pytest.raises(ValueError):
        fence.Fence(link)
    gate.path.rename(tmp_path / "orig")
    gate.path.symlink_to(tmp_path / "orig")
    with pytest.raises(OSError):
        gate.status("a" * 32)


@pytest.mark.parametrize(
    "attr,bad",
    [("node", "e" * 32), ("idle", 1), ("generation", "42"), ("version", True)],
)
def test_wrong_receipt(attr, bad):
    packet = {"version": 1, "node": "a" * 32, "idle": True, "generation": "b" * 32}
    assert fence.generation(packet, "a" * 32)
    assert not fence.generation(packet | {attr: bad}, "a" * 32)


def test_attempt_exclusion_and_no_cross_project_data(e):
    e.register(e.cwd, "demo")
    other = Engine(e.cfg, e.cwd)
    node = make(e)
    task = "abc012" * 5 + "ab"
    with lease.Attempt(e, "demo", task).own() as owner:
        with pytest.raises(Failure), lease.Attempt(other, "other", None).own():
            pytest.fail()
        assert lease.current(other)["phase"] == "READY"
        assert not e.providers.stopped({"task_id": task})
        owner.sending(None)
        e.db.execute("UPDATE remote_inference SET heartbeat=1")
        lease.recover(other)
        assert lease.projection(other, "demo")[0]["state"] == "STALE"
        lease.heartbeat(e)
        assert lease.projection(other, "demo")[0]["state"] == "ACTIVE"
        assert task in json.dumps(lab_api.nodes(e, "demo"))
        packet = json.dumps(lab_api.nodes(e, "other"))
        assert task not in packet and owner.token not in packet
        assert node.has_owner()
        with pytest.raises(ValueError, match="busy"):
            node.submit(change())
        with pytest.raises(ValueError, match="remote inference"):
            lab_backup.require_idle(e)
        owner.received()
    assert not lease.current(e)
    with lease.Attempt(e, "other", None).own() as new:
        assert not lease.release(e, owner.token, "READY")
        assert lease.current(e)["attempt"] == new.token
    other.db.close()


@run
async def test_killed_owner_between_send_and_response(e):
    # Leave an uncommitted-to-the-peer request by actually exiting the owner process.
    code = """
import sys,os
from worker.policy import load, ROOT
from worker.engine import Engine
from worker import strata_lease as lease
cfg=load(ROOT/'config.example.toml')
cfg.workspace_root=sys.argv[1]
e=Engine(cfg)
with lease.Attempt(e,'demo',None).own() as a:
    if sys.argv[2]=='SENDING':
        a.sending(None)
    os._exit(31)
"""
    for phase in ("READY", "SENDING"):
        p = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-B", "-c", code, str(e.root), phase],
            timeout=10,
            check=False,
        )
        assert p.returncode == 31
        assert lease.current(e)["phase"] == phase
        await e.recover()
        if phase == "READY":
            assert not lease.current(e)
    assert lease.current(e)["phase"] == "VERIFYING"
    assert e.providers.read("pool/strata")["reason"] == "uncertain"


@run
async def test_cancel_consult_requires_proof_even_after_idle(e):
    e.register(e.cwd, "demo")
    node = make(e)
    a = node.adapter
    peer = Inference(node)
    started = asyncio.Event()
    calls = []

    async def dispatch(req):
        if req.url.path == strata.CHAT:
            calls.append(1)
            started.set()
            await asyncio.Event().wait()
        return peer.http(req)

    a.client.transport = httpx.MockTransport(dispatch)
    question = "private-fixture-query-267"
    with patch.object(sm, "command", side_effect=peer.command):
        task = asyncio.create_task(
            strata.consult(e, "demo", {"question": question}, lambda: True)
        )
        await asyncio.wait_for(started.wait(), 5)
        row = lease.current(e)
        assert row["phase"] == "SENDING" and not row["task"]
        (local,) = lab_api.local_reservations(e)["workloads"]
        assert local["kind"] == "STRATA_BRIDGE" and not e.all()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert lease.current(e)["phase"] == "VERIFYING"
        assert not lab_api.local_reservations(e)["workloads"]
        assert not e.reserved and not e.all()
        assert e.providers.pool(a)["reason"] == "uncertain"
        peer.live.update(active=0, running=0, queued=0, state="idle")
        await strata.reconcile(e, a)
        with pytest.raises(ValueError):
            await strata.consult(e, "demo", {"question": "next"}, lambda: True)
        with pytest.raises(ValueError, match="drain first"):
            await provider_api.perform(
                e, provider_api.Action(provider="strata", action="disable")
            )
        await provider_api.perform(
            e, provider_api.Action(provider="strata", action="drain")
        )
        e.providers.tick()
        assert e.providers.options("strata")["draining"]
        assert question not in "\n".join(e.db.iterdump())
        assert not e.all() and len(calls) == 1
        with pytest.raises(ValueError):
            await lease.confirm_offline(e, row["attempt"])
        peer.frame = status(
            mode="gaming", manual=True, loaded=False, service="inactive"
        )
        with pytest.raises(ValueError):
            await lease.confirm_offline(e, "0" * 32)
        await lease.confirm_offline(e, row["attempt"])
        assert not lease.current(e)
        e.providers.tick()
        assert not e.providers.options("strata")["enabled"] and len(calls) == 1


@run
async def test_cancellation_before_mode_transition(e):
    node = make(e)
    with patch.object(node.gate, "exchange", side_effect=AssertionError):
        node.submit(change())
        await node.close()
        assert not node.has_owner() and not node.blocked
        assert node.op["state"] == "REFUSED"


class Peer(Inference):
    """The same node primitive runs for both clients, behind test authentication."""

    def __init__(self, node, gate):
        super().__init__(node)
        self.gate = gate
        self.frame = status()
        self.live.update(state="idle", active=0, running=0, queued=0)
        self.generations = []
        self.fail = ""
        self.cached = None
        self.replay = False
        node.e.cfg.strata.fence_node_id = gate.status("a" * 32)["node"]
        node.adapter.client.transport = httpx.MockTransport(self.http)

    def http(self, request):
        if request.url.path != "/health":
            assert request.headers["authorization"] == "Bearer " + DUMMY
        if request.url.path == "/v1/status":
            if not self.replay:
                self.cached = self.gate.status(request.headers[fence.CHALLENGE])
            return httpx.Response(200, json={"loaded": True, fence.KEY: self.cached})
        if request.url.path != strata.CHAT:
            return super().http(request)
        token = request.headers[fence.HEADER]
        self.generations.append(token)
        if self.fail == "late":
            raise httpx.ReadTimeout("before enqueue")
        self.gate.begin(token)
        self.posts += 1
        if self.fail == "lost":
            raise httpx.ReadTimeout("no response")
        self.gate.complete(token)
        if self.fail == "tool" and self.posts == 1:
            return httpx.Response(200, json=answer(tool()))
        if self.fail == "bad":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json=answer())


@run
async def test_fenced_failure_requires_fresh_receipt_after_restart(e):
    e.register(e.cwd, "demo")
    node = make(e)
    gate = fence.Fence.provision(e.root / "remote")
    peer = Peer(node, gate)
    peer.fail = "lost"
    with patch.object(sm, "command", side_effect=peer.command):
        res = await strata.consult(e, "demo", {"question": "test"}, lambda: True)
        assert res["status"] == "unavailable" and peer.posts == 1
    old = lease.current(e)
    assert old["phase"] == "VERIFYING"
    other = Engine(e.cfg, e.cwd)
    await other.recover()
    reboot = make(other)
    a = reboot.adapter
    fresh = Peer(reboot, fence.Fence(gate.root))
    with patch.object(sm, "command", side_effect=fresh.command):
        # Even with identical aggregate idle telemetry the active node gate wins.
        await strata.reconcile(other, a)
        assert lease.current(other) and not fresh.posts
        gate.complete(peer.generations[0])
        fresh.replay = True
        await strata.reconcile(other, a)
        assert lease.current(other)
        fresh.replay = False
        await strata.reconcile(other, a)
        assert not lease.current(other)
        assert other.providers.pool(a)["state"] == "CLOSED" and not fresh.posts
        result = await strata.consult(other, "demo", {"question": "next"}, lambda: True)
        assert result["status"] == "ok" and fresh.posts == 1
        assert peer.generations != fresh.generations
        assert not lease.resolved(other, old["attempt"])
    other.db.close()


@run
async def test_late_request_rejected_after_epoch_rotation(e):
    e.register(e.cwd, "demo")
    node = make(e)
    peer = Peer(node, fence.Fence.provision(e.root / "remote"))
    peer.fail = "late"
    with patch.object(sm, "command", side_effect=peer.command):
        res = await strata.consult(e, "demo", {"question": "test"}, lambda: True)
        assert res["status"] == "unavailable"
        await strata.reconcile(e, node.adapter)
        assert lease.current(e)["phase"] == "VERIFYING"
        future = time.time_ns() + (fence.TTL + 2) * 10**9
        with patch.object(time, "time_ns", return_value=future):
            await strata.reconcile(e, node.adapter)
            assert not lease.current(e)
            with pytest.raises(ValueError):
                peer.gate.begin(peer.generations[0])
    assert peer.posts == 0


@run
async def test_new_generation_each_turn_and_no_review_bypass(e):
    e.register(e.cwd, "demo")
    node = make(e)
    peer = Peer(node, fence.Fence.provision(e.root / "remote"))
    peer.fail = "tool"
    with patch.object(sm, "command", side_effect=peer.command):
        i = e.submit(
            job(kind="analyze", provider="strata", role="researcher", paths=["app.py"])
        )["task_id"]
        await e.live[i]
        t = e.task(i)
        assert t["status"] == "COMPLETED" and not t.get("approval")
        assert len(set(peer.generations)) == 2 and not lease.current(e)


@run
async def test_missing_receipt_fails_closed(e):
    node = make(e)
    peer = Inference(node)
    e.cfg.strata.fence_node_id = "1" * 32
    with patch.object(sm, "command", side_effect=peer.command):
        await strata.refresh(e, force=True)
        assert not e.providers.usable(node.adapter, on_demand=True)
        assert not peer.posts and not lease.current(e)


@run
async def test_two_databases_one_node_http(e):
    """Two separate schedulers race through real local TCP. No model or real data."""
    import tempfile
    from pathlib import Path

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    from .test_system import fixture

    gate = fence.Fence.provision(e.root / "remote")
    probe = gate.status("a" * 32)
    simultaneous = asyncio.Barrier(2)
    accepted, refused = [], []
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route("/{rest:path}", methods=["GET", "POST"])
    async def route(req: Request):
        path = req.url.path
        if path != "/health" and req.headers.get("authorization") != "Bearer " + DUMMY:
            return JSONResponse({}, 401)
        if path == "/health":
            return {
                "status": "ok",
                "images": False,
                "api_key": True,
                "model": strata.MODEL,
                "max_context": 32768,
                "loaded": True,
            }
        if path == "/v1/models":
            return {"data": [{"id": strata.MODEL}]}
        if path == "/v1/status":
            return {
                "loaded": True,
                fence.KEY: gate.status(req.headers[fence.CHALLENGE]),
            }
        if path == "/metrics":
            return {"live": {"state": "idle", "queued": 0, "running": 0}}
        if path != strata.CHAT or req.method != "POST":
            return JSONResponse({}, 404)
        await req.body()
        epoch = req.headers[fence.HEADER]
        await asyncio.wait_for(simultaneous.wait(), 5)
        replica = fence.Fence(gate.root)
        try:
            replica.begin(epoch)
        except ValueError:
            refused.append(epoch)
            return JSONResponse({}, 429)
        accepted.append(epoch)
        await asyncio.sleep(0.05)
        replica.complete(epoch)
        return answer()

    with tempfile.TemporaryDirectory() as tmp:
        other = fixture(Path(tmp))
        for engine in (e, other):
            engine.register(engine.cwd, "demo")
            a = make(engine).adapter
            engine.cfg.strata.fence_node_id = probe["node"]
            a.client = strata.Client(DUMMY)
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        )
        runner = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(8):
                while not server.started and not runner.done():
                    await asyncio.sleep(0.02)
            port = server.servers[0].sockets[0].getsockname()[1]
            assert port != 18080
            with (
                patch.object(strata, "ORIGIN", f"http://127.0.0.1:{port}"),
                patch.object(sm, "command", return_value=status()),
            ):
                results = await asyncio.gather(
                    *(
                        strata.consult(
                            engine, "demo", {"question": "synthetic"}, lambda: True
                        )
                        for engine in (e, other)
                    )
                )
            assert sorted(x["status"] for x in results) == ["ok", "unavailable"]
            assert accepted == refused == [probe["generation"]]
            rejected = (e, other)[
                next(i for i, v in enumerate(results) if v["status"] == "unavailable")
            ]
            assert lease.current(rejected)["phase"] == "VERIFYING"
            with (
                patch.object(strata, "ORIGIN", f"http://127.0.0.1:{port}"),
                patch.object(sm, "command", return_value=status()),
            ):
                await strata.reconcile(rejected, rejected.providers.adapters["strata"])
            assert all(not lease.current(engine) for engine in (e, other))
            assert gate.status("b" * 32)["idle"]
        finally:
            server.should_exit = True
            await runner
            other.db.close()


def test_old_schema_preserves_other_provider_history(e):
    e.providers.save("provider/kimi", last_success=123)
    e.db.execute("DROP TABLE remote_inference")
    for _ in range(2):
        new = Engine(e.cfg, e.cwd)
        assert not lease.current(new)
        assert new.providers.read("provider/kimi")["last_success"] == 123
        new.db.close()


@run
async def test_gaming_never_sends_recovery_probe(e):
    node = make(e)
    peer = Peer(node, fence.Fence.provision(e.root / "remote"))
    node.status = status(mode="gaming", manual=True, loaded=False, service="inactive")
    a = node.adapter
    a.client.peer = e.cfg.strata.fence_node_id
    with lease.Attempt(e, "demo", None).own() as owner:
        owner.sending("f" * 32)
    a.client.transport = httpx.MockTransport(
        lambda req: pytest.fail("unexpected network request")
    )
    await strata.reconcile(e, a)
    assert lease.current(e)["phase"] == "VERIFYING" and peer.posts == 0


@run
async def test_standalone_cannot_bypass_node_admission(e):
    node = make(e)
    standalone = Engine(e.cfg, e.cwd)
    a = standalone.providers.adapters["strata"]
    a.client = strata.Client(
        DUMMY,
        transport=httpx.MockTransport(lambda req: pytest.fail("unexpected request")),
    )
    with pytest.raises(Failure, match="mode_blocked"):
        await a.invoke(e.cfg, None, "fixture", None, None, guard=lambda: None)
    e.providers.save("strata-operation", state="DRAIN")
    with (
        pytest.raises(Failure, match="mode_blocked"),
        lease.Attempt(e, "demo", None).own(),
    ):
        pytest.fail()
    assert not lease.current(e)
    with pytest.raises(ValueError, match="busy"):
        node.submit(change())
    standalone.db.close()


@pytest.mark.parametrize("reply", [401, 403, 429, 503, 502, 200])
def test_unproven_response_never_retried_or_released(e, reply):
    async def once():
        a = make(e).adapter
        peer = Inference(a.node)
        peer.frame = status()
        peer.live.update(state="idle")

        def handle(req):
            if req.url.path != strata.CHAT:
                return peer.http(req)
            peer.posts += 1
            return httpx.Response(
                reply,
                json={
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 9},
                },
                headers={"retry-after": "0"},
            )

        metered = []
        a.client.transport = httpx.MockTransport(handle)
        with patch.object(sm, "command", side_effect=peer.command):
            with pytest.raises(Failure):
                await a.invoke(
                    e.cfg,
                    None,
                    "fixture",
                    None,
                    None,
                    guard=lambda: None,
                    on_usage=metered.append,
                )
            assert lease.current(e)["phase"] == "VERIFYING"
            await strata.reconcile(e, a)
            assert e.providers.pool(a)["reason"] == "uncertain"
            assert peer.posts == 1
            if reply == 200:
                assert (
                    metered[-1]["input_tokens"] == 12
                    and metered[-1]["output_tokens"] == 9
                )
            else:
                assert metered[-1]["measured_requests"] == 0

    asyncio.run(once())


@run
async def test_legacy_without_controller_requires_closed_tunnel(e):
    with lease.Attempt(e, "demo", None).own() as owner:
        owner.sending(None)
    with patch.object(sm, "command", side_effect=sm.Refused("not_installed")):
        with (
            patch.object(asyncio, "open_connection", side_effect=TimeoutError),
            pytest.raises(TimeoutError),
        ):
            await lease.confirm_offline(e, owner.token)
        assert lease.current(e)
        with patch.object(
            asyncio, "open_connection", side_effect=ConnectionRefusedError
        ):
            await lease.confirm_offline(e, owner.token)
            assert not lease.current(e)
            e.providers.save("pool/strata", reason="", state="CLOSED")
            make(e)
            with lease.Attempt(e, "demo", None).own() as other:
                other.sending(None)
            with pytest.raises(sm.Refused):
                await lease.confirm_offline(e, other.token)
            assert lease.current(e)


@run
async def test_ambiguous_dispatch_not_reassigned_on_later_recovery(e):
    e.register(e.cwd, "demo")
    node = make(e)
    peer = Inference(node)
    peer.code = 503
    with patch.object(sm, "command", side_effect=peer.command):
        i = e.submit(
            job(kind="analyze", provider="strata", role="researcher", paths=["app.py"])
        )["task_id"]
        await e.live[i]
        t = e.task(i)
        assert t["status"] == "WAITING_FOR_PROVIDER" and t["reason"] == "uncertain"
        assert peer.posts == 1 and not t.get("approval")
        peer.frame = status(
            mode="gaming", manual=True, loaded=False, service="inactive"
        )
        await lease.confirm_offline(e, lease.current(e)["attempt"])
        e.providers.save("provider/strata", last_success=time.time() + 1)
        e.providers.save("pool/strata", state="CLOSED", reason="")
        assert e.providers.choose(t) == (None, "uncertain")
        e.providers.tick()
        assert i not in e.live and peer.posts == 1


def test_private_node_status_does_not_expose_active_generation(tmp_path):
    gate = fence.Fence.provision(tmp_path / "gpu")
    token = gate.status("1" * 32)["generation"]
    gate.begin(token)
    assert token not in json.dumps(gate.status("2" * 32))
    assert fence.operator_status(gate)["interrupted_generation"] == token
    gate.complete(token)
    assert not fence.operator_status(gate)["interrupted_generation"]
    assert token != gate.status("3" * 32)["generation"]
    with pytest.raises(ValueError):
        gate.begin(token)

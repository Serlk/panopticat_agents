"""Disposable controllers and SQLite only. No real GPU or SSH."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from worker import center, strata, supervision
from worker import strata_mode as sm

from .test_providers import Fake
from .test_strata import DUMMY, answer, grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run, submit


def status(**kw):
    return {
        "mode": "ai",
        "service": "active",
        "profile": "compact-32.json",
        "loaded": True,
        "manual": False,
        "game": False,
        "auto": False,
        "active": 0,
        "queued": 0,
        "context": 32768,
        "model": strata.MODEL,
        "vram_mib": 15000.5,
        "hotspot_c": 43.0,
    } | kw


def make(e):
    node = sm.Node(e, grant(e))
    node.delay = 0.001
    node.last = time.time()
    node.status = status()
    node.gate.path = e.root / "missing"
    return node


def change(mode="gaming", letter="a"):
    return sm.Change(mode=mode, operation_id=letter * 32)


@run
async def test_process_boundary(e):
    exe = e.root / "mode"
    with patch.object(sm, "CONTROLLER", exe):
        with pytest.raises(sm.Refused, match="not_installed"):
            await sm.command("status")
        with pytest.raises(sm.Refused, match="invalid_action"):
            await sm.command("ai; echo")
        for payload, error in [
            ("invalid", "invalid_status"),
            ('{"mode":"ai","mode":"ai"}', "invalid_status"),
            ("x" * 8200, "output_limit"),
            ('{"error":"api-key-secret"}', "controller_error"),
            (json.dumps(status(active="bad")), "invalid_status"),
            (json.dumps(status(ssh="private-diagnostics")), None),
        ]:
            exe.write_text(
                "#!/usr/bin/python3 -I\nimport os,sys\nassert 'FAKE_SECRET' not in os.environ and sys.argv[1:]==['status'] and not sys.stdin.read()\nprint('private-diagnostics',file=sys.stderr)\nprint("
                + repr(payload)
                + ")"
            )
            exe.chmod(0o700)
            with patch.dict("os.environ", {"FAKE_SECRET": "private-diagnostics"}):
                if error:
                    with pytest.raises(sm.Refused, match=error):
                        await sm.command("status")
                else:
                    assert "private" not in str(await sm.command("status"))


@run
async def test_private_status_and_no_barrier(e):
    node = make(e)
    app = center.app_for(e)
    path = "/api/providers/strata/mode"
    body = change().model_dump()
    async with httpx.AsyncClient(
        base_url=center.ORIGIN,
        headers={"Origin": center.ORIGIN},
        transport=httpx.ASGITransport(app=app),
    ) as c:
        for role in ["read", "control"]:
            c.cookies.clear()
            c.headers.pop("x-csrf", None)
            code = (await c.post("/api/session", json={})).json()["code"]
            e.pair({"code": code, "role": role})
            data = (await c.get("/api/monitor")).json()
            assert data["strata"]["node"]["status"]["hotspot_c"] == 43
            assert (await c.post(path, json=body)).status_code == 403
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        assert (
            await c.post(path, json=body, headers={"Origin": "http://elsewhere"})
        ).status_code == 403
        for extra in (
            {"mode": "arbitrary"},
            {"host": "example"},
            {"operation_id": "bad"},
        ):
            assert (await c.post(path, json=body | extra)).status_code == 422
        with patch.object(sm, "command") as cmd:
            assert (await c.post(path, json=body)).status_code == 202
            if node.running:
                await node.running
            retry = (await c.post(path, json=body)).json()
            assert (
                retry["reason"] == "no_shared_barrier" and retry["state"] == "REFUSED"
            )
            assert (await c.post(path, json=body | {"mode": "ai"})).status_code == 409
            assert (
                await c.post(path, json=change(letter="b").model_dump())
            ).status_code == 409
            cmd.assert_not_awaited()


@run
async def test_passive_states_do_not_wake_or_reassign(e):
    node = make(e)
    a = node.adapter
    a.client = AsyncMock()
    node.status = status(game=True)
    with patch.object(sm, "command", return_value=node.status) as cmd:
        t = await submit(e, kind="analyze", provider="strata", role="researcher")
        cmd.assert_awaited_once_with("status")
        for sample, reason in [
            (status(game=True), "STEAM"),
            (status(mode="gaming", manual=True), "GAMING"),
            (status(mode="standby", loaded=True), "UNREADY"),
            (status(mode="standby", loaded=False, auto=True), "PROFILE_UNSUPPORTED"),
            (status(mode="standby", loaded=False, active=None), "node_busy"),
            (status(mode="standby", loaded=False, service="inactive"), "UNREADY"),
            (status(mode="transition"), "TRANSITION"),
            (status(context=65536), "PROFILE_UNSUPPORTED"),
            (status(mode="offline"), "OFFLINE"),
            (status(mode="busy"), "BUSY"),
        ]:
            cmd.return_value = sample
            await node.poll(True)
            assert await a.inspect(e.cfg) == (
                "BUSY" if reason == "node_busy" else reason
            )
            assert e.providers.choose(t) == (None, reason)
            assert not e.providers.usable(a)
            await strata.reconcile(e, a)
        cmd.side_effect = sm.Refused("offline")
        await node.poll(True)
        assert a.probe(e.cfg) == "MODE_UNKNOWN"
        a.client.inspect.assert_not_awaited()


@run
async def test_steam_and_busy(e):
    node = make(e)
    node.status = status(game=True)
    with patch.object(sm, "command") as cmd:
        node.submit(change("ai"))
        await node.running
        assert node.op["reason"] == "game_active"
        cmd.assert_not_awaited()


@run
async def test_dual_scheduler_confirmation(e):
    # Real local protocol connection to a disposable peer missing one ack.
    node = make(e)
    node.gate.path = e.root / "fence"

    async def accept(r, w):
        data = json.loads(await r.readline())
        w.write(
            json.dumps(
                data | {"node": True, "laptop": False, "ingress": True, "latched": True}
            ).encode()
            + b"\n"
        )
        await w.drain()
        w.close()

    async with await asyncio.start_unix_server(accept, node.gate.path):
        node.gate.path.chmod(0o600)
        assert not node.gate.available()
        node.gate.enabled = True
        with patch.object(sm, "command") as cmd:
            node.submit(change())
            await node.running
            assert node.op["reason"] == "barrier_unknown" and node.blocked
            cmd.assert_not_awaited()


@run
async def test_switch_drain_delay_reconnect_and_manual_pause(e):
    node = make(e)
    e.providers.save("provider/strata", paused=True)
    node.adapter.client = AsyncMock()
    node.adapter.client.inspect.return_value = {"state": "idle", "queued": 0}
    steps = []

    async def rpc(verb, op):
        steps.append(verb)

    node.gate.exchange = rpc
    frames = iter(
        [
            status(active=1),
            status(queued=1),
            status(),
            status(mode="transition", loaded=False),
            status(),
        ]
    )

    async def cli(action):
        steps.append(action)
        if action == "ai":
            raise sm.Refused("timeout")
        return next(frames)

    with patch.object(sm, "command", side_effect=cli):
        node.submit(change("ai"))
        assert node.reason() == "MODE_DRAIN"
        assert node.submit(change("ai"))["state"] == "BARRIER"
        with pytest.raises(ValueError):
            node.submit(change(letter="b"))
        await node.running
    assert steps == [
        "hold",
        "status",
        "status",
        "status",
        "check",
        "switch",
        "status",
        "status",
        "release",
    ]
    assert node.op["state"] == "COMPLETED" and not node.blocked
    assert e.providers.options("strata")["paused"]
    node.adapter.client.inspect.assert_awaited_once()
    another = make(e)
    assert another.submit(change("ai"))["state"] == "COMPLETED"
    assert another.running is None


@run
async def test_uncertain_is_latched_and_errors_sanitized(e):
    node = make(e)

    async def lost(verb, op):
        if verb == "switch":
            raise sm.Refused("barrier_unknown")

    node.gate.exchange = lost
    with patch.object(sm, "command", return_value=status()) as cli:
        node.submit(change("gaming"))
        await node.running
        assert node.op["reason"] == "barrier_unknown"
        cli.assert_awaited_once_with("status")
    assert node.blocked and make(e).blocked
    assert "private-diagnostics" not in json.dumps(e.events())


@run
async def test_busy_explicit_fallback_and_recovery(e):
    node = make(e)
    a = node.adapter
    node.status = status(active=1)
    e.providers.adapters["codex"] = Fake("codex")
    opts = {"kind": "analyze", "provider": "strata", "role": "researcher"}
    grant_ = e.cfg.allowed_projects["demo"]
    grant_.providers = ["kimi", "codex"]
    with patch.object(sm, "command", return_value=node.status) as cmd:
        t = await submit(e, **opts)
        cmd.assert_awaited_once_with("status")
    assert t["local_only"] and not e.providers.choose(t)[0]
    grant_.strata_codex_fallback = True
    assert not e.providers.choose(t)[0]
    with patch.object(sm, "command", return_value=node.status):
        assert (await submit(e, **opts))["owner"] == "codex"
    a.metrics = {"state": "idle", "queued": 0}
    e.providers.quarantine_strata()
    await strata.reconcile(e, a)
    assert e.providers.pool(a)["state"] == "OPEN"
    e.providers.save("pool/strata", state="HALF_OPEN", reason="", probe=t["task_id"])
    t.update(owner="strata", attempts=[{"provider": "strata"}])
    e.providers.finish(t, sm.Failure("mode_blocked"))
    assert not e.providers.pool(a)["probe"] and t["attempts"][0]["failed"] is None
    node.status = status()
    assert e.providers.choose(t)[0] == "strata"


@run
async def test_stop_retry_on_steam(e):
    node = make(e)
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return httpx.Response(503, headers={"retry-after": "0"})

    client = strata.Client("dummy", transport=httpx.MockTransport(handler))
    client.node = node
    with (
        patch.object(sm, "command", return_value=status(game=True)),
        patch("worker.strata.asyncio.sleep", new=AsyncMock()),
        pytest.raises(sm.Failure, match="mode_blocked"),
    ):
        await client.request("/health")
    assert calls == ["/health"]


@run
async def test_synthetic_mode_sequence(e):
    node = make(e)
    node.gate.exchange = AsyncMock()
    node.adapter.client = AsyncMock()
    node.adapter.client.inspect.return_value = {"state": "idle", "queued": 0}
    frames = status()
    switches = []

    async def cmd(action):
        nonlocal frames
        if action != "status":
            switches.append(action)
            frames = status(
                mode="ai" if action == "auto" else action,
                loaded=action in ("ai", "auto"),
                manual=action == "gaming",
                auto=action == "auto",
                profile="auto-32.json" if action == "auto" else "compact-32.json",
            )
        return frames

    async def switch(verb, op):
        if verb == "switch":
            await cmd(node.op["mode"])

    node.gate.exchange = switch
    sequence = ["standby", "ai", "gaming", "ai", "auto"]
    with patch.object(sm, "command", side_effect=cmd):
        for i, action in enumerate(sequence):
            node.last_request = -10
            node.submit(change(action, str(i)))
            await node.running
            assert node.op["state"] == "COMPLETED"
    assert switches == sequence and node.adapter.client.inspect.await_count == 3


def cold(auto=False):
    return sm.projected(
        status(
            mode="standby",
            loaded=False,
            auto=auto,
            profile="auto-32.json" if auto else "compact-32.json",
        )
    )


class Inference:
    def __init__(self, node, auto=False):
        self.node = node
        self.frame = cold(auto)
        self.live = {"queued": 0, "state": "unloaded"}
        self.posts = 0
        self.endpoints = []
        self.code = 200
        self.before_post = None
        node.adapter.client = strata.Client(
            DUMMY, transport=httpx.MockTransport(self.http)
        )

    async def command(self, action):
        assert action == "status"
        return dict(self.frame)

    def http(self, request):
        path = request.url.path
        self.endpoints.append(path)
        if path == strata.CHAT:
            self.posts += 1
            assert request.method == "POST"
            assert json.loads(request.content)["messages"][-1]["role"] == "user"
            if self.code != 200:
                return httpx.Response(self.code, headers={"retry-after": "0"})
            self.frame.update(mode="ai", loaded=True)
            self.live["state"] = "idle"
            return httpx.Response(200, json=answer())
        assert request.method == "GET"
        if path == "/health":
            return httpx.Response(
                200,
                json={
                    "loaded": self.frame["loaded"],
                    "api_key": True,
                    "model": strata.MODEL,
                    "max_context": 32768,
                    "images": False,
                    "status": "ok",
                },
            )
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": strata.MODEL}]})
        if path == "/v1/status":
            return httpx.Response(200, json={"loaded": self.frame["loaded"]})
        assert path == "/metrics"
        if self.before_post:
            self.before_post()
        return httpx.Response(200, json={"live": self.live})


@run
async def test_real_job_only_wakes_sleeping_strata(e):
    e.register(e.cwd, "demo")
    node = make(e)
    a = node.adapter
    for auto in (False, True):
        peer = Inference(node, auto)
        with patch.object(sm, "command", side_effect=peer.command):
            await strata.refresh(e, force=True)
            assert node.reason() == ("AUTO_SLEEP" if auto else "STANDBY")
            assert a.probe(e.cfg) == "ON_DEMAND"
            assert not e.providers.usable(a)
            assert supervision.local_state(e, "demo") == "AVAILABLE"
            assert peer.endpoints == ["/health", "/v1/models", "/v1/status", "/metrics"]
            assert peer.posts == 0
            with pytest.raises(sm.Failure, match="mode_blocked"):
                await a.invoke(
                    e.cfg, None, "rank", None, None, guard=lambda: None, ranking=True
                )
            with pytest.raises(sm.Failure, match="mode_blocked"):
                await a.client.request(strata.CHAT, {})
            assert not peer.posts
            if not auto:
                e.providers.save("pool/strata", state="HALF_OPEN", reason="network")
            request = job(
                provider="auto" if auto else "strata",
                kind="analyze",
                role="researcher",
                paths=["app.py"],
                complexity="small",
            )
            task = e.submit(request, allow_local_routing=True)
            await e.live[task["task_id"]]
            result = e.task(task["task_id"])
            assert result["status"] == "COMPLETED" and result["owner"] == "strata", (
                result["reason"]
            )
            assert result["local_only"] and not result.get("approval")
            assert peer.posts == 1 and e.providers.pool(a)["state"] == "CLOSED"
            assert a.client.guard is None and a.client.cold_profile is None
            await strata.refresh(e, force=True)
            assert a.probe(e.cfg) == "CONFIGURED"
            assert peer.posts == 1


@run
async def test_cold_preflight_rechecks_and_never_blindly_repeats(e):
    node = make(e)
    a = node.adapter
    for change in (
        {"game": True},
        {"manual": True},
        {"mode": "transition"},
        {"active": 1},
        {"queued": 1},
        {"context": 65536},
        {"profile": "auto-32.json", "auto": True},
        {"service": "inactive"},
    ):
        peer = Inference(node)
        peer.before_post = lambda change=change, peer=peer: peer.frame.update(change)
        with (
            patch.object(sm, "command", side_effect=peer.command),
            pytest.raises(sm.Failure, match="mode_blocked"),
        ):
            await a.invoke(e.cfg, None, "task", None, None, guard=lambda: None)
        assert not peer.posts
    for metrics in (
        {},
        {"state": "unloaded", "queued": True},
        {"state": "unloaded", "queued": 1},
        {"state": "loading", "queued": 0},
    ):
        peer = Inference(node)
        peer.live = metrics
        with (
            patch.object(sm, "command", side_effect=peer.command),
            pytest.raises(sm.Failure, match="mode_blocked"),
        ):
            await a.invoke(e.cfg, None, "task", None, None, guard=lambda: None)
        assert not peer.posts
    peer = Inference(node)
    peer.code = 503
    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(sm.Failure, match="network"),
    ):
        await a.invoke(e.cfg, None, "task", None, None, guard=lambda: None)
    assert peer.posts == 1
    assert a.client.guard is None and a.client.cold_profile is None


@run
async def test_quarantine_recovery_does_not_generate_or_replay(e):
    node = make(e)
    a = node.adapter
    peer = Inference(node)
    e.providers.quarantine_strata()
    with patch.object(sm, "command", side_effect=peer.command):
        await node.poll(True)
        peer.live["queued"] = 1
        await strata.reconcile(e, a)
        assert e.providers.pool(a)["state"] == "OPEN"
        peer.live["queued"] = 0
        await strata.reconcile(e, a)
        assert e.providers.pool(a)["state"] == "CLOSED" and peer.posts == 0
        assert e.providers.choose({"reason": "uncertain", "provider": "strata"}) == (
            None,
            "uncertain",
        )


@run
async def test_snapshot_and_guard_races(e):
    node = make(e)
    a = node.adapter
    peer = Inference(node)
    peer.frame = status()
    peer.live = {"state": "idle", "queued": 0}

    def switch():
        peer.frame = cold()
        node.status = dict(peer.frame)

    peer.before_post = switch
    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(sm.Failure, match="mode_blocked"),
    ):
        await a.invoke(e.cfg, None, "task", None, None, guard=lambda: None)
    assert peer.posts == 0
    peer = Inference(node)

    def cancel():
        if a.client.cold_profile is None and a.client.guard is not None:
            raise asyncio.CancelledError

    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(asyncio.CancelledError),
    ):
        await a.invoke(e.cfg, None, "task", None, None, guard=cancel)
    assert not peer.posts and not a.client.guard
    node.blocked = True
    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(sm.Failure, match="mode_blocked"),
    ):
        await a.invoke(e.cfg, None, "task", None, None, guard=lambda: None)
    assert not peer.posts


@run
async def test_unload_control_independent_of_inference_profile(e):
    node = make(e)
    frame = cold(True)
    frame.update(profile="auto-64.json", context=65536)
    with patch.object(sm, "command", return_value=frame):
        await node.verify("standby")
    assert node.admission() == "PROFILE_UNSUPPORTED"


@run
async def test_consultation_cold_ipc(e):
    import os
    from contextlib import chdir
    from pathlib import Path

    from worker import ipc

    e.daemon = True
    e.register(e.cwd, "demo")
    node = make(e)
    a = node.adapter
    sock = Path.home() / ".cache/codex-tmp" / f"consult-{os.getpid()}.sock"
    marker = "not-persisted-unique-test"
    data = {"question": marker, "evidence": "selected excerpt"}
    with chdir(e.cwd), patch.object(ipc, "address", return_value=sock):
        async with await ipc.listen(e, sock, reload=False):
            for auto in (False, True):
                peer = Inference(node, auto)
                a.last_preflight = 0
                a.checked = 0
                with patch.object(sm, "command", side_effect=peer.command):
                    res = await ipc.call("strata_advice", data)
                    assert res["status"] == "ok" and peer.posts == 1
                    assert not e.all() and marker not in json.dumps(e.events())
                    assert not a.lock.locked()
            for extra in (
                {"project": "other"},
                {"tools": []},
                {"evidence": "token=fake-secret-value"},
            ):
                with pytest.raises(ValueError):
                    await ipc.call("strata_advice", data | extra)
            e.providers.save("provider/strata", paused=True)
            with pytest.raises(ValueError):
                await ipc.call("strata_advice", data)
            assert peer.posts == 1
            e.providers.save("provider/strata", paused=False)
            with chdir(e.cwd.parent), pytest.raises(ValueError):
                await ipc.call("strata_advice", data)


@run
async def test_consultation_guard_and_single_post(e):
    e.register(e.cwd, "demo")
    node = make(e)
    a = node.adapter
    for reason in ("game", "blocked", "disconnected", "uncertain", "paused"):
        e.providers.save("provider/strata", paused=False)
        e.providers.save("pool/strata", state="CLOSED", reason="", next=0)
        node.blocked = False
        peer = Inference(node)
        state = {"connected": True}
        with patch.object(sm, "command", side_effect=peer.command):
            await strata.refresh(e, force=True)

            def change_state(reason=reason, peer=peer, state=state):
                if reason == "game":
                    peer.frame.update(game=True)
                if reason == "blocked":
                    node.blocked = True
                if reason == "disconnected":
                    state["connected"] = False
                if reason == "paused":
                    e.providers.save("provider/strata", paused=True)

            if reason == "uncertain":
                peer.code = 503
            peer.before_post = change_state
            result = await strata.consult(
                e, "demo", {"question": "test"}, lambda state=state: state["connected"]
            )
            assert result["status"] == "unavailable" and peer.posts == int(
                reason == "uncertain"
            )
            assert not a.lock.locked() and a.client.guard is None


@run
async def test_consultation_breaker_and_drain(e):
    from worker import provider_api

    e.register(e.cwd, "demo")
    a = grant(e)
    a.client = AsyncMock()
    a.client.inspect.return_value = {"state": "idle", "queued": 0}
    for reason in ("auth", "rate_limit", "network"):
        e.providers.save("pool/strata", state="CLOSED", reason="", next=0)
        a.client.request.side_effect = sm.Failure(reason)
        res = await strata.consult(e, "demo", {"question": "test"}, lambda: True)
        assert res["status"] == "unavailable" and e.providers.pool(a)["state"] == "OPEN"
        with pytest.raises(ValueError):
            await strata.consult(e, "demo", {"question": "test"}, lambda: True)
        assert a.consulting is None
        if reason == "auth":
            # A rejected transport must be replaced before testing other failures.
            assert a.client is None and a.health == "AUTH_REQUIRED"
            a.client = AsyncMock()
            a.client.inspect.return_value = {"state": "idle", "queued": 0}
            await strata.refresh(e, force=True)
            assert e.providers.pool(a)["state"] == "HALF_OPEN"
            a.client.request.assert_not_awaited()
    e.providers.save("pool/strata", state="CLOSED", reason="", next=0)

    async def hold(*args, **kw):
        assert a.consulting == "demo"
        with pytest.raises(ValueError, match="drain first"):
            await provider_api.perform(
                e, provider_api.Action(action="disable", provider="strata")
            )
        return answer()

    a.client.request.side_effect = hold
    assert (await strata.consult(e, "demo", {"question": "test"}, lambda: True))[
        "status"
    ] == "ok"
    assert a.consulting is None


@run
async def test_grounded_admission_after_revision_await(e):
    node = make(e)
    a = node.adapter
    for change in (
        {"game": True},
        {"queued": 1},
        {"profile": "auto-32.json", "auto": True},
        {"mode": "ai", "loaded": True},
    ):
        peer = Inference(node)

        async def verify(change=change):
            await asyncio.sleep(0)
            node.status.update(change)

        with (
            patch.object(sm, "command", side_effect=peer.command),
            pytest.raises(sm.Failure, match="mode_blocked"),
        ):
            await a.invoke(
                e.cfg, None, "task", None, None, guard=lambda: None, before_send=verify
            )
        assert not peer.posts

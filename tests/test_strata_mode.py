"""Disposable controllers and SQLite only. No real GPU or SSH."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from worker import center, strata
from worker import strata_mode as sm

from .test_providers import Fake
from .test_strata import grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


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
            (status(mode="standby", loaded=False), "STANDBY"),
            (status(mode="standby", loaded=False, auto=True), "AUTO_SLEEP"),
            (status(mode="transition"), "TRANSITION"),
            (status(context=65536), "PROFILE_UNSUPPORTED"),
            (status(mode="offline"), "OFFLINE"),
            (status(mode="busy"), "BUSY"),
        ]:
            cmd.return_value = sample
            await node.poll(True)
            assert await a.inspect(e.cfg) == reason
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
        "ai",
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
    for i, err in enumerate(["busy", "low_free_vram", "offline"]):
        node = make(e)
        node.gate.exchange = AsyncMock()

        async def cli(action, err=err):
            if action != "status":
                raise sm.Refused(err)
            return status()

        with patch.object(sm, "command", side_effect=cli):
            node.submit(change("gaming", str(i)))
            await node.running
            assert node.op["reason"] == (err if i < 2 else "verification_failed")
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
            )
        return frames

    sequence = ["standby", "ai", "gaming", "ai", "auto"]
    with patch.object(sm, "command", side_effect=cmd):
        for i, action in enumerate(sequence):
            node.last_request = -10
            node.submit(change(action, str(i)))
            await node.running
            assert node.op["state"] == "COMPLETED"
    assert switches == sequence and node.adapter.client.inspect.await_count == 3

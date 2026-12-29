import json
import os
from pathlib import Path
from unittest.mock import patch

from worker import ipc
from worker.observe import record
from worker.server import build

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@run
async def test_rpc_and_registry(e):
    sock = Path.home() / ".cache/codex-tmp" / ("test-" + str(os.getpid()) + ".sock")
    e.daemon = True
    e.register(e.cwd, "demo")
    with (
        patch.object(ipc, "address", return_value=sock),
        patch.object(Path, "cwd", return_value=e.cwd),
    ):
        async with await ipc.listen(e, sock, reload=False):
            m = build(None)
            r = await m.call_tool("kimi_health", {})
            assert r[1]["project"]["decision"] == "allowed", r
            e.cfg.allowed_projects["demo"].safe_only = True
            response = await m.call_tool(
                "project_profile",
                {"action": "effective_config", "restrictions": {"max_kimi_workers": 1}},
            )
            assert response[1]["values"]["safe"]
            assert response[1]["sources"]["safe"] == "global.agent"
            assert response[1]["values"]["max_kimi_workers"] == 1
            args = {
                "kind": "PreToolUse",
                "id": "123",
                "session": "abc",
                "tool": "Bash",
                "input": "fake-secret",
            }
            await ipc.call("observe", args)
            await ipc.call("observe", args)
            events = e.events()
            assert "fake-secret" not in json.dumps(events)
            assert (
                len(
                    [
                        r
                        for r in events
                        if r["session_id"] and r["event_type"] == "TOOL_STARTED"
                    ]
                )
                == 1
            )
            assert e.events(events[-1]["event_id"]) == []
            assert e.options()["paused"] is False
            assert sock.stat().st_mode & 0o777 == 0o600


@run
async def test_watch(e):
    root = e.cwd.parent / "second"
    root.mkdir()
    (root / ".git").mkdir()
    with patch.object(Path, "home", return_value=root.parent):
        record(e, root, {"kind": "SessionStart", "session": "a"})
    e.register(e.cwd, "demo")
    assert len(list(e.db.execute("SELECT id FROM registry"))) == 2
    assert len(e.cfg.allowed_projects) == 1


@run
async def test_http(e):
    import httpx

    from worker.center import ORIGIN, app_for

    app = app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as c:
        assert (await c.get("/api/monitor")).status_code == 401
        assert (await c.get("/health", headers={"Host": "evil.com"})).status_code == 403
        assert (
            await c.post("/api/session", json={}, headers={"Origin": "http://evil"})
        ).status_code == 403
        c.headers["Origin"] = ORIGIN
        reg = (await c.post("/api/session", json={})).json()
        e.pair({"code": reg["code"], "role": "read"})
        assert (await c.get("/api/monitor")).json()["projects"][0]["id"] == "demo"
        assert (
            await c.post("/api/control", json={"action": "paused", "value": True})
        ).status_code == 403
        c.cookies.clear()
        reg = (await c.post("/api/session", json={})).json()
        e.pair({"code": reg["code"], "role": "control"})
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        assert (
            await c.post("/api/control", json={"action": "paused", "value": True})
        ).status_code == 200
        assert e.options()["paused"]
        assert (
            await c.post("/api/control", json={"action": "approve"})
        ).status_code == 422
        assert (
            await c.post("/api/control", json={"action": "mode", "value": "x" * 9000})
        ).status_code == 413
        assert (
            await c.post("/api/control", json={"action": "parallel", "value": 100})
        ).status_code == 409
        assert "Content-Security-Policy" in (await c.get("/health")).headers


@run
async def test_mcp_restart(e):
    import asyncio

    from worker import runtime

    from .test_system import job

    sock = Path.home() / ".cache/codex-tmp" / ("restart-" + str(os.getpid()) + ".sock")
    e.daemon = True
    release = asyncio.Event()

    async def simulated(*a):
        await release.wait()
        return "s", {"summary": "result"}, 1

    with (
        patch.object(ipc, "address", return_value=sock),
        patch.object(Path, "cwd", return_value=e.cwd),
        patch.object(runtime, "invoke", simulated),
    ):
        async with await ipc.listen(e, sock, reload=False):
            m = build(None)
            async with m._mcp_server.lifespan(m._mcp_server):
                out = await m.call_tool("kimi_analyze", {"job": job().model_dump()})
                i = out[1]["task_id"]
            await asyncio.sleep(0.2)
            assert e.task(i)["status"] == "RUNNING"
            release.set()
            await e.live[i]
            second = build(None)
            assert (await second.call_tool("kimi_status", {"task_id": i}))[1][
                "status"
            ] == "COMPLETED"
            assert (await second.call_tool("kimi_collect", {}))[1]["result"][0][
                "task_id"
            ] == i


@run
async def test_reconcile_and_priority(e):
    from worker.center import Action, perform
    from worker.engine import Engine
    from worker.store import move

    from .test_system import job

    perform(e, Action(action="paused", value=True))
    i = e.submit(job())["task_id"]
    await e.close()
    perform(e, Action(action="priority", id=i, value=3))
    t = e.task(i)
    assert t["priority"] == 3
    move(t, "RUNNING")
    e.save(t)
    other = Engine(e.cfg, e.cwd)
    await ipc.reconcile(other)
    assert (
        other.task(i)["status"] == "WAITING_FOR_PROVIDER"
        and other.task(i)["owner"] == "unassigned"
    )
    with e.lock("orchestrator"):
        import pytest

        with pytest.raises(ValueError, match="busy"), other.lock("orchestrator"):
            raise AssertionError


@run
async def test_review_visibility_and_injection(e):
    import httpx

    from worker import runtime
    from worker.center import ORIGIN, app_for

    from .test_system import submit

    async def harmless(*args):
        return "example", {"summary": "<img src=x onerror=alert(1)>"}, 5

    with patch.object(runtime, "invoke", harmless):
        t = await submit(e, kind="research")
    app = app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        reg = (await c.post("/api/session", json={})).json()
        e.pair({"code": reg["code"], "role": "read"})
        out = await c.get("/api/monitor")
        assert out.headers["content-type"].startswith("application/json")
        assert "script-src 'self'" in out.headers["content-security-policy"]
        assert out.json()["tasks"][0]["summary"].startswith("<img")
        i = t["task_id"]
        await c.get("/api/review/" + i)
        assert not e.task(i).get("reviewed")
        assert (
            await c.post("/api/control", json={"action": "apply", "id": i})
        ).status_code == 422


def test_quota_projection():
    from worker.limits import windows

    obj = {
        "rateLimits": {
            "primary": {
                "usedPercent": 21,
                "resetsAt": 1234,
                "internal": "not included",
            },
            "secondary": None,
            "credits": {"available": 42},
        }
    }
    assert windows(obj) == [{"window": "primary", "usedPercent": 21, "resetsAt": 1234}]
    assert not windows({})


@run
async def test_desktop_session_is_private(e):
    import httpx
    import pytest

    from worker.center import ORIGIN, app_for

    app = app_for(e)
    sock = Path.home() / ".cache/codex-tmp" / ("native-" + str(os.getpid()) + ".sock")
    e.daemon = True
    with (
        patch.object(ipc, "address", return_value=sock),
        patch.object(Path, "cwd", return_value=Path("/")),
    ):
        async with await ipc.listen(e, sock, reload=False):
            browser = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url=ORIGIN,
                headers={"Origin": ORIGIN},
            )
            native = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url=ORIGIN,
                headers={"Origin": ORIGIN},
            )
            async with browser, native:
                assert (await browser.post("/api/session", json={})).json()[
                    "role"
                ] == "pending"
                assert (
                    await browser.post("/api/desktop_session", json={})
                ).status_code == 404
                with pytest.raises(ValueError):
                    await ipc.call("desktop_session", {"role": "control"})
                cookie = (await ipc.call("desktop_session", {}))["cookie"]
                assert (await ipc.call("desktop_session", {}))["cookie"] == cookie
                assert cookie not in str(await ipc.call("desktop_health", {}))
                native.cookies.set("pc_session", cookie)
                session = (await native.post("/api/session", json={})).json()
                assert session["role"] == "control"
                assert (
                    await native.post(
                        "/api/control", json={"action": "paused", "value": True}
                    )
                ).status_code == 403
                assert (await browser.get("/api/monitor")).status_code == 401
                assert (await native.get("/api/monitor")).status_code == 200
                assert (
                    await native.post(
                        "/api/control",
                        json={"action": "logout"},
                        headers={"x-csrf": session["csrf"]},
                    )
                ).status_code == 200
                assert (await native.get("/api/monitor")).status_code == 401
                assert (await ipc.call("desktop_session", {}))["cookie"] != cookie
                assert cookie not in json.dumps(e.events())


@run
async def test_heartbeat_requires_live_process_and_skips_redundant_writes(e):
    import asyncio
    import sqlite3
    from contextlib import closing

    import httpx

    from worker.center import ORIGIN, app_for
    from worker.rag_compare import database_version

    e.db.execute("INSERT INTO heartbeat VALUES(1,9999999999)")
    app = app_for(e, live=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        assert (await c.get("/health")).status_code == 503
        with closing(sqlite3.connect(e.root / "state.sqlite")) as watcher:
            pulse = asyncio.create_task(ipc.heartbeat(e))
            await asyncio.sleep(0)
            try:
                assert (await c.get("/health")).status_code == 200
                assert [
                    tuple(row) for row in watcher.execute("SELECT pid FROM heartbeat")
                ] == [(os.getpid(),)]
                before = database_version(e.db), database_version(watcher)
                ipc.pulse(e)
                assert before == (database_version(e.db), database_version(watcher))
                code = (await c.post("/api/session", json={})).json()["code"]
                e.pair({"code": code, "role": "read"})
                stamp, tick, committed = e.daemon_beat
                with patch("worker.center.load", return_value=e.cfg):
                    assert (await c.get("/api/monitor")).json()["heart"] == stamp
                e.daemon_beat = (stamp, tick, committed - 16)
                assert (await c.get("/health")).status_code == 503
                e.daemon_beat = (stamp + 3600, tick - 16, committed)
                assert (await c.get("/health")).status_code == 503
            finally:
                pulse.cancel()
                await asyncio.gather(pulse, return_exceptions=True)
            assert e.daemon_beat is None
            assert (await c.get("/health")).status_code == 503
            assert not e.db.in_transaction


@run
async def test_pulse_rejects_read_only_store(e):
    import sqlite3

    import pytest

    e.db.execute("PRAGMA query_only=ON")
    try:
        with pytest.raises(sqlite3.OperationalError):
            await ipc.heartbeat(e)
        assert e.daemon_beat is None
        assert not e.db.in_transaction
    finally:
        e.db.execute("PRAGMA query_only=OFF")


def test_heartbeat_write_boundary_and_atomic_failure(e):
    import sqlite3

    import pytest

    for tick in (0, 4, 8, 12, 16, 20):
        ipc.pulse(e, lambda tick=tick: tick)
        assert e.daemon_beat[2] == (0 if tick < 12 else 12)
    last = e.daemon_beat
    e.db.execute("INSERT INTO heartbeat VALUES(-1,1)")
    previous = list(e.db.execute("SELECT * FROM heartbeat ORDER BY pid"))
    e.db.execute("""CREATE TRIGGER stop_beat BEFORE INSERT ON heartbeat
        BEGIN SELECT RAISE(ABORT,'write refused'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="write refused"):
        ipc.pulse(e, lambda: 24)
    assert e.daemon_beat == last
    assert list(e.db.execute("SELECT * FROM heartbeat ORDER BY pid")) == previous
    assert not e.db.in_transaction


@run
async def test_live_heartbeat_external_writer_yields_and_recovers(e):
    import asyncio
    import sys

    import httpx

    from worker.center import ORIGIN, app_for

    app = app_for(e, live=True)
    with_writer = """
import sqlite3,sys
db = sqlite3.connect(sys.argv[1],isolation_level=None)
db.execute("BEGIN IMMEDIATE")
print("locked",flush=True)
sys.stdin.readline()
db.rollback()
db.close()
"""
    other = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        with_writer,
        str(e.root / "state.sqlite"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    pulse = None
    try:
        assert await asyncio.wait_for(other.stdout.readline(), 5) == b"locked\n"
        timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN
        ) as c:
            pulse = asyncio.create_task(ipc.heartbeat(e))
            await asyncio.sleep(0)
            assert not pulse.done() and e.daemon_beat is None
            assert not e.db.in_transaction
            assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
            assert (await c.get("/health")).status_code == 503
            other.stdin.close()
            assert await asyncio.wait_for(other.wait(), 5) == 0
            async with asyncio.timeout(4):
                while e.daemon_beat is None and not pulse.done():
                    await asyncio.sleep(0.01)
            assert (await c.get("/health")).status_code == 200
            assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
    finally:
        other.stdin.close()
        await other.wait()
        if pulse:
            pulse.cancel()
            await asyncio.gather(pulse, return_exceptions=True)


@run
async def test_busy_pulse_deadline_and_cancellation(e):
    import asyncio
    import sqlite3
    from contextlib import closing

    import pytest

    with closing(sqlite3.connect(e.root / "state.sqlite")) as other:
        other.execute("BEGIN IMMEDIATE")
        e.db.execute("PRAGMA busy_timeout=35")
        with pytest.raises(ipc.WriterBusy):
            await asyncio.wait_for(ipc.heartbeat(e), 1)
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 35
        e.db.execute("PRAGMA busy_timeout=3000")
        pulse = asyncio.create_task(ipc.heartbeat(e))
        await asyncio.sleep(0)
        pulse.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pulse
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
        assert e.daemon_beat is None
        assert not e.db.in_transaction
        other.rollback()
    ipc.pulse(e)
    assert e.daemon_beat


@run
async def test_busy_pulse_does_not_retry_after_late_wakeup(e):
    import pytest

    with (
        patch.object(ipc, "time") as clock,
        patch.object(ipc, "pulse", side_effect=[ipc.WriterBusy(), None]) as attempt,
    ):
        clock.monotonic.side_effect = [100, 100.1, 104]
        with pytest.raises(ipc.WriterBusy):
            await ipc.bounded_pulse(e)
        assert attempt.call_count == 1
        assert e.daemon_beat is None

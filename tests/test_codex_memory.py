"""Codex telemetry tests. No real procfs, jobs, pressure or daemon."""

import asyncio
import json
import time
from unittest.mock import patch

import httpx
import pytest

from worker import codex_history as history
from worker import codex_pressure as pressure
from worker import routing
from worker.center import ORIGIN, app_for
from worker.codex_memory import Monitor, summary
from worker.codex_proc import Collector
from worker.engine import Job
from worker.observe import record

from .test_codex_proc import linux as linux  # noqa: PLC0414
from .test_codex_proc import process, write_stat
from .test_profiles import add, put
from .test_system import e as e  # noqa: PLC0414
from .test_system import job

GIB = 1024**2
CFG = pressure.Settings()
API = "/api/codex-memory"


def point(track, i, ram=1024, swap=0, activity="idle", children=0):
    row = {
        "id": "client",
        "client": {"pss": None if ram is None else ram * 1024, "swap": swap * 1024},
        "children": {"pss": children * 1024},
        "tree": {},
        "activity": activity,
    }
    track.record(row, i * 30, CFG)
    return row


def test_swap_movement_idle_unknown_and_gap():
    idle, unknown, swap = (history.Track() for _ in range(3))
    for i in range(61):
        a = point(idle, i, 1024 + i * 200 / 60)
        b = point(unknown, i, 1024 + i * 200 / 60, activity="unknown")
        c = point(swap, i, 1024 - i * 500 / 60, i * 500 / 60)
        if i < 60:
            assert not a["alerts"]
    assert a["trend_total"] == b["trend_total"] == 400
    assert a["alerts"] == ["growth"] and not b["alerts"]
    assert c["trend_ram"] == -1000 and c["trend_total"] == 0 and not c["alerts"]
    assert point(idle, 61, 1250)["alerts"] == ["growth"]
    assert idle.active["growth"] == 1800
    assert point(idle, 62, activity="active")["alerts"] == []
    assert point(idle, 65)["trend_total"] is None
    missing = point(idle, 66, None)
    assert missing["last_ok"] == 1950 and missing["trend_ram"] is None


def test_hysteresis_per_level_and_consumer():
    track = history.Track()
    for i in range(3):
        row = point(track, i, children=5120)
    assert row["alerts"] == ["children"]
    for i in range(3, 6):
        row = point(track, i, 2048)
        if i < 5:
            assert "high" not in row["alerts"]
    assert row["alerts"] == ["high"]
    for i in range(6, 9):
        row = point(track, i, 4096)
    assert row["alerts"] == ["critical"]
    for i in range(9, 12):
        row = point(track, i, 1910)
    assert row["alerts"] == ["high"]
    for i in range(12, 15):
        row = point(track, i, 1800)
    assert row["alerts"] == []


def test_dwell_release_and_stale():
    p = pressure.Pressure()
    for at, gb, expected in [
        (0, 7, 0),
        (30, 4, 0),
        (60, 4, 0),
        (90, 4, 1),
        (120, 2, 1),
        (150, 2, 1),
        (180, 2, 2),
        (210, 4.5, 2),
        (240, 4.5, 2),
        (270, 4.5, 2),
        (300, 4.5, 2),
        (330, 4.5, 1),
        (360, 6.5, 1),
        (390, 6.5, 1),
        (420, 6.5, 1),
        (450, 6.5, 1),
        (480, 6.5, 0),
    ]:
        p.observe(gb * GIB, at, CFG)
        assert p.level == expected
    p.observe(1, 510, CFG)
    p.observe(None, 540, CFG)
    p.observe(1, 570, CFG)
    assert p.level == 0 and not p.stale(630) and p.stale(631)


def test_admission_preserves_owner_pause_and_dependencies(e, linux):
    e.daemon = True
    add(e, "other")
    put(e, text='priority=3\nram_class="high"')
    put(e, "other", text="priority=0")
    e.codex_memory = m = Monitor(e, Collector(*linux))
    with patch.object(e, "start"):
        first = e.submit(job(kind="analyze"))["task_id"]
        second = e.submit(
            Job(project="other", task="test", criteria=["ok"], kind="analyze")
        )["task_id"]
    now = time.monotonic()
    for i in [125, 95, 65]:
        m.pressure.observe(4 * GIB, now - i, CFG)
    m.pressure.observe(2 * GIB, now - 60, CFG)
    assert routing.ready(e)[0] == first
    m.change(e, pressure.Settings(guard=True))
    m.pressure.observe(2 * GIB, now - 30, CFG)
    assert routing.ready(e)[0] == second
    with pytest.raises(ValueError, match="busy"), e.slot("BALANCED", e.task(first)):
        pytest.fail()
    assert pressure.reason(1, None, False) is None
    assert summary(e, m, {"role": "control"})["policy"]["blocked"] == [
        {"project": "demo", "task": first, "reason": "heavy"}
    ]
    with e.slot("BALANCED", e.task(second)):
        m.pressure.observe(2 * GIB, now, CFG)
        assert m.pressure.level == 2 and routing.ready(e) is None
        assert e.reserved == {second: "other"}
    assert routing.ready(e)[0] == second
    e.db.execute(
        "UPDATE options SET config=?", (json.dumps(e.options() | {"paused": True}),)
    )
    m.pressure.last = now - 61
    assert not pressure.applied(e) and e.options()["paused"]
    assert summary(e, m, {"role": "control"})["stale"]
    assert len(e.all()) == 2 and not e.reserved
    e.cfg.allowed_projects["demo"].identity = "different"
    assert routing.ready(e)[0] == second


def test_history_limits_expiry_and_restart(e, linux):
    proc, sys = linux
    path = process(proc, 22, "codex", pss=GIB)
    e.codex_memory = m = Monitor(e, Collector(proc, sys))

    async def simulate():
        start = time.time() - 120
        await asyncio.gather(m.poll(e, wall=start), m.poll(e, wall=start))
        assert not m.error
        key = next(iter(m.active))
        assert len(history.series(m.path, m.pin, key, "hour", start, 100)) == 1
        for i in range(1, 4):
            await m.poll(e, wall=start + i * 30)
        assert len(history.series(m.path, m.pin, key, "hour", start + 90, 2)) == 2
        write_stat(path, 22, "codex", 1, 999)
        await m.poll(e, wall=start + 120)
        assert key not in m.active and m.rows[key]["ended"] == start + 120
        new = next(iter(m.active))
        assert new != key and len(m.tracks[new].points) == 1
        m2 = Monitor(e, m.collector)
        assert m2.active == {new}
        await m.poll(e, wall=start + 2 * history.DAY)
        assert not history.series(m.path, m.pin, key, "day", start + 90, 100)
        assert history.series(m.path, m.pin, key, "week", start + 90, 100)
        await m.poll(e, wall=start + 8 * history.DAY)
        assert not history.series(m.path, m.pin, key, "week", start + 90, 100)

    asyncio.run(simulate())


def test_api_hook_access_revocation_settings(e, linux):
    proc, sys = linux
    process(proc, 10, "codex", pss=3 * GIB)
    process(proc, 20, "codex", pss=GIB)
    put(e)
    e.codex_memory = m = Monitor(e, Collector(proc, sys))
    app = app_for(e)
    args = {"session": "test-session", "turn": "one", "pid": 20}
    record(e, e.cwd, args | {"kind": "UserPromptSubmit"}, peer_pid=10)

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
            headers={"origin": ORIGIN},
        ) as c:
            assert (await c.get(API)).status_code == 401

            async def pair(role):
                c.cookies.clear()
                reg = (await c.post("/api/session", json={})).json()
                e.pair({"code": reg["code"], "role": role})
                c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                    "csrf"
                ] or ""

            await pair("read")
            start = time.time() - 100
            await m.poll(e, wall=start)
            assert not m.error
            data = (await c.get(API)).json()
            assert len(data["rows"]) == 1
            row = data["rows"][0]
            key = row["id"]
            assert row["activity"] == "active" and row["pid"] == 10
            assert (
                row["project"] == "demo"
                and row["task"]
                and row["session"] != "test-session"
            )
            record(e, e.cwd, args | {"kind": "Stop"}, peer_pid=10)
            for i in range(1, 4):
                await m.poll(e, wall=start + i * 30)
            assert m.rows[key]["activity"] == "idle"
            assert len((await c.get(API + "/notices")).json()["events"]) == 1
            path = API + "/history/" + key
            assert len((await c.get(path)).json()["points"]) == 4
            for query in ["?range=year", "?limit=2049", "?limit=1"]:
                assert (await c.get(path + query)).status_code == 422
            cfg = CFG.model_dump() | {"guard": True}
            assert (await c.post(API + "/settings", json=cfg)).status_code == 403
            e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
            assert (await c.get(path)).status_code == 404
            assert not (await c.get(API)).json()["rows"]
            assert not (await c.get(API + "/notices")).json()["events"]
            await pair("control")
            assert [r["pid"] for r in (await c.get(API)).json()["rows"]] == [20]
            assert (await c.get(path)).status_code == 404
            assert (
                await c.post(API + "/settings", json=cfg | {"recover_mib": 10})
            ).status_code == 422
            assert (
                await c.post(API + "/settings", json=cfg | {"enabled": False})
            ).status_code == 200
            assert not Monitor(e, m.collector).settings.enabled
            with patch.object(m.collector, "sample") as sample:
                await m.poll(e)
                sample.assert_not_called()
            del c.headers["x-csrf"]
            assert (await c.post(API + "/settings", json=cfg)).status_code == 403

    asyncio.run(check())


def test_rollup_missing_values_do_not_erase_valid_measurements(e, linux):
    m = Monitor(e, Collector(*linux))
    for k, ram in enumerate((400, None, 450)):
        history.save(
            m.path,
            m.pin,
            300 + k * 30,
            {},
            [],
            [("fixture", 300 + k * 30, ram, 0, ram, int(ram is None), 0, "{}")],
            [],
        )
    points = history.series(m.path, m.pin, "fixture", "week", 400, 720)
    assert len(points) == 1 and points[0]["gap"] and points[0]["pss"] == 425


def test_binding_survives_restart_and_unavailable_boot(e, linux):
    proc, sys = linux
    put(e)
    process(proc, 15, "codex", pss=GIB)
    e.codex_memory = m = Monitor(e, Collector(proc, sys))
    record(
        e,
        e.cwd,
        {"kind": "UserPromptSubmit", "session": "hook", "turn": "one"},
        peer_pid=15,
    )

    async def simulate():
        start = time.time()
        await m.poll(e, wall=start)
        key = next(iter(m.active))
        m2 = Monitor(e, m.collector)
        await m2.poll(e, wall=start + 30)
        assert not m2.error and m2.active == {key} and m2.rows[key]["project"] == "demo"
        (proc / "sys/kernel/random/boot_id").unlink()
        await m2.poll(e, wall=start + 60)
        assert m2.error and m2.active == {key} and not m2.rows[key]["ended"]
        m2.change(e, pressure.Settings(enabled=False))
        await m2.poll(e, wall=start + 8 * history.DAY)
        assert not m2.rows and not e.db.execute("SELECT id FROM cm_samples").fetchall()

    asyncio.run(simulate())


def test_no_duplicate_after_stale_and_pause(e, linux):
    from unittest.mock import AsyncMock

    from worker import runtime
    from worker.adapters import Kimi

    async def simulate():
        put(e, text='ram_class="high"')
        e.codex_memory = m = Monitor(e, Collector(*linux))
        m.change(e, pressure.Settings(guard=True))
        now = time.monotonic()
        for i in [60, 30, 0]:
            m.pressure.observe(4 * GIB, now - i, CFG)
        action = AsyncMock(return_value=("fixture", {"summary": "ok"}, 1))
        with (
            patch.object(Kimi, "probe", return_value="CONFIGURED"),
            patch.object(runtime, "invoke", action),
        ):
            key = e.submit(job(kind="analyze"))["task_id"]
            await asyncio.sleep(0.08)
            assert e.task(key)["status"] == "QUEUED" and not action.called
            e.db.execute(
                "UPDATE options SET config=?",
                (json.dumps(e.options() | {"paused": True}),),
            )
            m.pressure.last = now - 61
            e.event.set()
            await asyncio.sleep(0.08)
            assert e.options()["paused"] and not action.called
            e.db.execute(
                "UPDATE options SET config=?",
                (json.dumps(e.options() | {"paused": False}),),
            )
            e.event.set()
            await asyncio.wait_for(e.live[key], 5)
            assert e.task(key)["status"] == "COMPLETED" and action.await_count == 1
            assert len(e.all()) == 1

    asyncio.run(simulate())


def test_severe_only_blocks_new_accelerator_leases(e, linux):
    from worker import lab_workloads as hw

    put(e)
    e.codex_memory = m = Monitor(e, Collector(*linux))
    m.change(e, pressure.Settings(guard=True))
    token = hw.claim(e, "device-NPU", "NPU", "EMBEDDINGS", "fake")
    now = time.monotonic()
    for i in [60, 30, 0]:
        m.pressure.observe(2 * GIB, now - i, CFG)
    assert hw.reason(e, "NPU", continuing=token) == ""
    hw.release(e, token)
    with e.slot("BALANCED", {"task_id": "work", "project": "demo", "status": "QUEUED"}):
        assert hw.reason(e, "NPU") == "busy"
    assert hw.reason(e, "NPU") == ""


def test_partial_system_does_not_hide_measured_trees(e, linux):
    proc, sys = linux
    process(proc, 10, "codex", pss=GIB)
    (proc / "pressure/memory").unlink()
    e.codex_memory = m = Monitor(e, Collector(proc, sys))
    asyncio.run(m.poll(e))
    data = summary(e, m, {"role": "control"})
    assert data["partial"] and data["system"]["psi_some"] is None
    assert data["total_pss"] == GIB

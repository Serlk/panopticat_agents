"""Remote consultations occupy a local transport slot. Never contact model hosts."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from worker import (
    codex_pressure,
    lab_api,
    lab_backup,
    lab_capacity,
    p100,
    profiles,
    strata,
    usage,
)
from worker import lab_workloads as hw
from worker.engine import Engine

from .test_strata_mode import make
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

PRIVATE = "fixture-remote-input"
OK = {
    "status": "ok",
    "label": "error",
    "indices": [1],
    "temperature": 51,
    "prompt_eval_count": 17,
    "eval_count": 9,
}


def setup(e):
    e.register(e.cwd, "demo")
    e.cfg.allowed_projects["demo"].providers = ["codex", "kimi", "p100"]
    e.providers.save("provider/p100", enabled=True)


async def brief(e):
    return await p100.consult(
        e, p100.Brief(action="classify", lines=[PRIVATE], question="Extract error.")
    )


async def advice(e):
    return await strata.consult(
        e, "demo", {"question": PRIVATE, "evidence": "fixture"}, lambda: True
    )


@run
async def test_host_gate_before_transmission(e):
    setup(e)
    sent = AsyncMock(return_value=OK)
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
    ):
        for mode, drain in (
            ("GAMING", False),
            ("RENDERING", False),
            ("AI_INFERENCE", True),
        ):
            lab_capacity.configure(e, mode, drain)
            assert await brief(e) == {"status": "busy"}
        lab_capacity.configure(e, "DEVELOPMENT", False)
        for kind in sorted(hw.HOLD):
            token = hw.reserve(e, kind)
            assert await brief(e) == {"status": "busy"}
            hw.unreserve(e, token)
        with patch.object(hw, "training_turn", return_value=True):
            assert await brief(e) == {"status": "busy"}
        with (
            patch.object(codex_pressure, "applied", return_value=2),
            patch.object(codex_pressure, "occupied", return_value=True),
        ):
            assert await brief(e) == {"status": "busy"}
        sent.assert_not_awaited()
    assert not e.reserved and not usage.breakdown(e) and not e.all()


@run
async def test_local_bridge_lifetime_and_cancel(e):
    setup(e)
    other = Engine(e.cfg, e.cwd)
    started = asyncio.Event()

    async def hold(data, check):
        check()
        started.set()
        await asyncio.Event().wait()

    try:
        with (
            patch.object(p100, "installed", return_value=True),
            patch.object(p100, "exchange", hold),
        ):
            call = asyncio.create_task(brief(e))
            await asyncio.wait_for(started.wait(), 3)
            try:
                assert list(e.reserved.values()) == ["demo"]
                assert not e.all()
                assert not hw.reason(e, "NPU")
                (row,) = lab_api.local_reservations(other)["workloads"]
                assert row["kind"] == "P100_BRIDGE" and row["state"] == "ACTIVE"
                assert PRIVATE not in json.dumps(row)
                assert next(iter(e.reserved)) not in json.dumps(row)
                with pytest.raises(ValueError):
                    hw.reserve(other, "GAMING")
                with pytest.raises(ValueError):
                    lab_backup.require_idle(other)
                await hw.reconcile(other, startup=True)
                assert hw.occupied(other)
                lab_capacity.configure(other, "DEVELOPMENT", True)
                assert not call.done()
            finally:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
            assert not e.reserved and not hw.occupied(other)
            assert not e.all() and not e.providers.adapters["p100"].consulting
    finally:
        other.db.close()


@run
async def test_project_limit_serial_and_safe(e):
    setup(e)
    sent = AsyncMock(return_value=OK)
    e.cfg.max_parallel_tasks = 2
    e.cfg.default_mode = "BALANCED"
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
    ):
        p = profiles.stored(e, "demo")[1].model_copy(update={"max_kimi_workers": 1})
        with (
            patch.object(profiles, "stored", return_value=(0, p)),
            e.slot("BALANCED", {"task_id": "local", "project": "demo"}),
        ):
            assert await brief(e) == {"status": "busy"}
        with patch.object(
            e,
            "running_jobs",
            return_value=[{"project": "demo", "profile": {"parallel": False}}],
        ):
            assert await brief(e) == {"status": "busy"}
        with e.slot("BALANCED"):
            e.cfg.default_mode = "SAFE"
            assert await brief(e) == {"status": "busy"}
            sent.assert_not_awaited()
            e.cfg.default_mode = "BALANCED"
            assert (await brief(e))["status"] == "ok"
            sent.assert_awaited_once()
    assert not e.reserved and not hw.occupied(e)


@run
async def test_strata_consult_gate_preserves_non_task_meter(e):
    setup(e)
    make(e)
    a = e.providers.adapters["strata"]

    async def invoke(*args, **kwargs):
        (row,) = lab_api.local_reservations(e)["workloads"]
        assert row["kind"] == "STRATA_BRIDGE" and row["device"] == "CPU"
        assert not e.all()
        kwargs["on_usage"]({"usage": {"prompt_tokens": 15, "completion_tokens": 8}})
        return {"status": "ok"}

    with (
        patch.object(strata, "refresh", AsyncMock()),
        patch.object(a, "invoke", side_effect=invoke) as sent,
    ):
        lab_capacity.configure(e, "DEVELOPMENT", True)
        assert (await advice(e))["status"] == "unavailable"
        sent.assert_not_awaited()
        lab_capacity.configure(e, "DEVELOPMENT", False)
        assert (await advice(e))["status"] == "ok"
        sent.assert_awaited_once()
    assert not e.reserved and not hw.occupied(e)
    assert not e.all()
    (row,) = usage.breakdown(e)
    assert row["source"] == "ask_qwen" and row["attempts"] == 1


@run
async def test_auth_withheld_after_computation_keeps_meter(e):
    setup(e)

    async def revoke(data, check):
        check()
        e.cfg.allowed_projects["demo"].providers.remove("p100")
        return OK

    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", revoke),
    ):
        assert await brief(e) == {"status": "unconfirmed"}
    (row,) = usage.breakdown(e)
    assert (
        row["input_tokens"] == 17 and row["output_tokens"] == 9 and row["attempts"] == 1
    )
    data = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE source='p100' AND event_type='TOOL_COMPLETED'"
    ).fetchone()[0]
    assert json.loads(data)["released"] is False
    assert "indices" not in data and PRIVATE not in data
    assert not e.all() and not hw.occupied(e)


@run
async def test_client_reservation_fenced_during_database_contention(e):
    from .test_cpu_contention import writer

    setup(e)
    e.cfg.max_parallel_tasks = 1
    with writer(e) as other:
        with e.consultation_slot("demo", "p100") as admitted:
            assert admitted
            other.execute("BEGIN IMMEDIATE")
        (row,) = hw.projection(e, "demo")[1]
        assert row["state"] == "VERIFYING"
        with e.consultation_slot("demo", "p100") as admitted:
            assert not admitted
        assert not e.reserved and not e.all()
        other.rollback()
    await hw.reconcile(e)
    assert not hw.occupied(e) and not e.cpu_retirements
    with e.consultation_slot("demo", "p100") as admitted:
        assert admitted


@run
async def test_stale_local_bridge_after_restart_preserves_strata_fence(e):
    from worker import strata_lease

    setup(e)
    make(e)
    with strata_lease.Attempt(e, "demo", None).own() as owner:
        owner.sending(None)
    assert strata_lease.blocked(e)
    other = Engine(e.cfg, e.cwd)
    try:
        # Simulate the former owner dying before releasing its local CPU claim.
        hw.claim(e, "slot-0", "CPU", "STRATA_BRIDGE", "transient-client")
        await hw.reconcile(other, startup=True)
        assert not hw.occupied(other)
        assert strata_lease.blocked(other) and not other.all()
    finally:
        other.db.close()


def test_reciprocal_serial_lock_before_running_commit(e):
    setup(e)
    e.cfg.max_parallel_tasks = 2
    e.cfg.default_mode = "BALANCED"
    other = Engine(e.cfg, e.cwd)
    serial = {
        "project": "demo",
        "task_id": "serial",
        "status": "QUEUED",
        "profile": {"parallel": False},
    }
    try:
        with e.consultation_slot("demo", "p100") as admitted:
            assert admitted
            with (
                pytest.raises(ValueError, match="busy"),
                other.slot("BALANCED", serial),
            ):
                pytest.fail("another engine admitted an exclusive worker")
            with other.slot("BALANCED", serial | {"profile": {"parallel": True}}):
                assert len(hw.projection(e, None)[1]) == 2
        with (
            other.slot("BALANCED", serial),
            e.consultation_slot("demo", "p100") as admitted,
        ):
            assert not admitted
        assert not e.reserved and not other.reserved and not hw.occupied(e)
    finally:
        other.db.close()


def test_standalone_respects_published_pressure(e):
    import time

    from worker import codex_history

    setup(e)
    e.cfg.max_parallel_tasks = 2
    e.cfg.default_mode = "BALANCED"
    other = Engine(e.cfg, e.cwd)
    try:
        e.db.executescript(codex_history.SCHEMA)
        e.db.execute(
            "INSERT INTO cm_admission VALUES(1,2,?,?)", (time.monotonic(), time.time())
        )
        assert not codex_pressure.applied(other)
        with e.slot("BALANCED", {"project": "demo", "task_id": "owner"}):
            with other.consultation_slot("demo", "p100") as admitted:
                assert not admitted
            e.db.execute("UPDATE cm_admission SET measured=measured-90")
            with other.consultation_slot("demo", "p100") as admitted:
                assert admitted
        with e.consultation_slot("demo", "p100") as admitted:
            assert admitted
            e.db.execute("UPDATE cm_admission SET measured=?", (time.monotonic(),))
            with (
                pytest.raises(ValueError, match="busy"),
                other.slot(
                    "BALANCED",
                    {"task_id": "queued", "project": "demo", "status": "QUEUED"},
                ),
            ):
                pytest.fail("another engine ignored published pressure")
    finally:
        other.db.close()


@run
async def test_desktop_health_only_counts_live_calls_and_indexed_jobs(e):
    import tempfile
    from pathlib import Path

    from worker import ipc
    from worker.events import _DESKTOP_ALERT

    setup(e)
    e.daemon = True
    with tempfile.TemporaryDirectory() as home:
        sock = Path(home) / "ipc"
        with patch.object(ipc, "address", return_value=sock):
            async with await ipc.listen(e, sock, reload=False):
                first = await ipc.call("desktop_health", {})
                mark = e.emit("POLICY_WARNING")
                assert mark > first["alerts"]
                for _ in range(10):
                    e.emit("TOOL_STARTED")
                for i, status in enumerate(
                    ["COMPLETED", "RUNNING", "CANCELLED", "QUEUED", "APPLYING"]
                ):
                    e.db.execute(
                        "INSERT INTO jobs VALUES(?,?,?)",
                        (str(i), "demo", json.dumps({"status": status})),
                    )
                q = f"EXPLAIN QUERY PLAN SELECT COALESCE(MAX(event_id),0) FROM events WHERE {_DESKTOP_ALERT}"
                assert any("desktop_alerts" in row[3] for row in e.db.execute(q))
                with patch.object(
                    e, "all", side_effect=AssertionError("full history scan")
                ):
                    info = await ipc.call("desktop_health", {})
                    assert (info["active"], info["queued"], info["alerts"]) == (
                        2,
                        1,
                        mark,
                    )
                    for key in ["p100", "strata"]:
                        with patch.object(
                            e.providers.adapters[key], "consulting", "demo"
                        ):
                            current = await ipc.call("desktop_health", {})
                            assert current["active"] == 3 and current["queued"] == 1
                    assert (await ipc.call("desktop_health", {})) == info

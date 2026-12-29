"""Disposable CPU sandboxes and simulated encoder/remote controller, no live model."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from worker import (
    lab_api,
    lab_backup,
    lab_capacity,
    lab_jobs,
    local_order,
    memory,
    runtime,
)
from worker import lab_workloads as hw
from worker.engine import Engine

from .test_lab_jobs import queued
from .test_strata_mode import make, status
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, run, submit


def rows(e):
    return hw.projection(e, "demo")[1]


def task(i):
    return {"project": "demo", "task_id": i}


def test_explicit_checks_only():
    assert (
        hw.check_kind(["/usr/bin/blender", "-b", "a.blend", "-f", "1"]) == "RENDERING"
    )
    assert hw.check_kind(["cmake", "--build", "out"]) == "COMPILATION"
    for cmd in [
        ["echo", "ninja"],
        ["sh", "-c", "blender -b -a"],
        ["cmake", "--version"],
        ["blender", "--version"],
        ["python3", "compile.py"],
    ]:
        assert hw.check_kind(cmd) == "TEST"


def test_device_readings(tmp_path):
    card = tmp_path / "drm/card1/device"
    card.mkdir(parents=True)
    (card / "mem_info_vram_used").write_text(str(7 * 1048576))
    (card / "gpu_busy_percent").write_text("104")
    zone = tmp_path / "thermal/thermal_zone2"
    zone.mkdir(parents=True)
    (zone / "type").write_text("x86_pkg_temp")
    (zone / "temp").write_text("49800")
    assert lab_api.local_sensors(tmp_path) == (
        [{"index": 1, "busy_percent": None, "vram_used_mb": 7, "vram_total_mb": None}],
        49.8,
    )


@run
async def test_reservations_cannot_steal_or_leak_owner(e):
    other = Engine(e.cfg, e.cwd)
    for kind in sorted(hw.HOLD):
        token = hw.reserve(e, kind)
        assert not lab_api.nodes(e, "demo")[0]["training"]
        with pytest.raises(ValueError), other.slot("BALANCED", task("first")):
            pytest.fail("unexpected launch")
        with pytest.raises(ValueError):
            hw.reserve(other, kind)
        await hw.reconcile(other, startup=True)
        assert rows(other)[0]["kind"] == kind
        assert token not in json.dumps(lab_api.nodes(other, "demo"))
        with pytest.raises(ValueError):
            hw.unreserve(other, "0" * 32)
        hw.unreserve(e, token)
    with e.slot("BALANCED", task("job1")):
        with pytest.raises(ValueError):
            hw.reserve(other, "RENDERING")
        with other.slot("BALANCED", task("job2")):
            assert len(rows(e)) == 2
            assert "job1" not in json.dumps(rows(e))
            assert lab_capacity.blocked(other) == "reserved"
            with pytest.raises(ValueError):
                lab_backup.verify(other)
    assert rows(e) == []
    other.db.close()


@run
async def test_blocked_task_queues_without_consuming_an_attempt(e):
    token = hw.reserve(e, "GAMING")
    action = AsyncMock(return_value=("fixture", {"summary": "ok"}, 1))
    with patch.object(runtime, "invoke", action):
        from .test_system import job

        i = e.submit(job(kind="analyze"))["task_id"]
        await asyncio.sleep(0.08)
        assert e.task(i)["status"] == "QUEUED" and not e.task(i)["attempts"]
        assert not action.called
        hw.unreserve(e, token)
        e.event.set()
        await e.live[i]
        assert e.task(i)["status"] == "COMPLETED" and action.await_count == 1
    assert not rows(e)


@run
async def test_other_engine_cannot_reap_live_owner_or_reused_slot(e):
    other = Engine(e.cfg, e.cwd)
    with e.slot("BALANCED", task("first")):
        old = e.db.execute("SELECT token FROM lab_workloads").fetchone()[0]
        e.db.execute("UPDATE lab_workloads SET heartbeat=1")
        assert rows(e)[0]["state"] == "STALE"
        await hw.reconcile(other, startup=True)
        hw.heartbeat(e)
        assert rows(e)[0]["state"] == "ACTIVE"
    with e.slot("BALANCED", task("first")):
        hw.release(other, old)
        assert len(rows(e)) == 1
    assert not rows(e)
    other.db.close()


@run
async def test_unknown_unit_survives_restart_and_prevents_training(e):
    with patch.object(lab_jobs, "can_train", return_value=True):
        i, _ = queued(e)
    unit = "kimi-worker-" + "a" * 32 + ".service"
    with e.slot("BALANCED", task("first"), workload="TEST"):
        assert not lab_jobs.pending(e)
        e.db.execute("INSERT INTO units VALUES(?,?,1)", (unit, "first"))
    other = Engine(e.cfg, e.cwd)
    assert rows(other)[0]["state"] == "VERIFYING"
    with patch.object(hw, "inactive", return_value=False):
        await hw.reconcile(other, startup=True)
        assert not lab_jobs.pending(other)
        assert not other.providers.stopped(task("first"))
    with patch.object(hw, "inactive", return_value=True) as probe:
        await hw.reconcile(other)
        probe.assert_awaited_once_with(unit)
    assert not rows(e) and lab_jobs.pending(other)[0]["task_id"] == i
    other.db.close()


@host
@run
async def test_actual_test_unit_bound_without_mcp_context(e):
    e.daemon = True
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
    assert runtime.job_context.get() is None
    i = t["task_id"]
    assert t["status"] == "REVIEW_PENDING"
    original = asyncio.create_subprocess_exec
    recorded = []

    async def observe(*args, **kw):
        if args[0] == "/usr/bin/systemd-run":
            assert runtime.job_context.get() == (e, i)
            assert e.db.execute("SELECT task FROM units").fetchone()[0] == i
            recorded.append(rows(e)[0]["kind"])
            assert not lab_api.nodes(e, "demo")[0]["training"]
        return await original(*args, **kw)

    with patch.object(asyncio, "create_subprocess_exec", side_effect=observe):
        result = await e.test(i)
    assert result["exit"] == 0 and recorded == ["TEST"]
    assert not rows(e) and runtime.job_context.get() is None
    assert e.task(i)["status"] == "REVIEW_PENDING" and not e.task(i)["approval"]


@run
async def test_npu_uncertain_and_recovery(e):
    other = Engine(e.cfg, e.cwd)

    async def failed(inputs):
        hw.sent(True)
        with pytest.raises(hw.Busy):
            await hw.accelerated(other, failed, [])
        assert rows(other)[0]["kind"] == "EMBEDDINGS"
        raise asyncio.CancelledError

    with patch.object(memory, "embed", failed), pytest.raises(asyncio.CancelledError):
        await memory.leased_embed(e, [{"task": "query", "text": "lease probe"}])
    assert rows(e)[0]["state"] == "VERIFYING"
    assert hw.DEVICE.get() is None
    with patch.object(hw, "inactive", return_value=False):
        await hw.reconcile(e, startup=True)
    with pytest.raises(hw.Busy):
        await hw.accelerated(other, failed, [])

    async def ack(request):
        assert request["op"] == "barrier-v1"
        return {"idle": request["nonce"]}

    with patch.object(hw, "inactive", return_value=True) as probe:
        with patch.object(local_order, "exchange", return_value={"idle": "forged"}):
            await hw.reconcile(other)
        assert rows(other)[0]["state"] == "VERIFYING"
        other.encoder_retry = 0
        with patch.object(local_order, "exchange", side_effect=ack):
            await hw.reconcile(other)
        assert probe.await_count == 2
    assert not rows(e)
    with patch.object(memory, "embed", return_value=[b"fixture"]):
        assert await memory.leased_embed(
            e, [{"task": "query", "text": "lease probe"}]
        ) == [b"fixture"]
    assert not rows(e)
    other.db.close()


@run
async def test_gaming_suppresses_encoder_and_cloud_retry(e):
    e.cfg.local_order = True
    lab_capacity.configure(e, "GAMING", False)
    with (
        patch.object(local_order, "encode", side_effect=AssertionError),
        patch.object(local_order.order_fallback, "enqueue", side_effect=AssertionError),
        patch.object(memory, "embed", side_effect=AssertionError),
    ):
        await local_order.cycle(e)
        assert e.local_status["state"] == "PAUSED"
        with pytest.raises(hw.Busy):
            await memory.leased_embed(e, [{"task": "query", "text": "lease probe"}])
    assert not rows(e)


def test_remote_stale_and_private_training_ids(e):
    node = make(e)
    node.status = status(game=True, mode="gaming", busy_pct=35)
    remote = lab_api.nodes(e, "demo")[1]
    assert (
        remote["gpu_percent"] == 35
        and remote["admission"] == "STEAM"
        and not remote["training"]
    )
    node.last = time.time() - 60
    stale = lab_api.nodes(e, "demo")[1]
    assert stale["health"] == "STALE" and all(
        stale[k] is None
        for k in ("game", "gpu_percent", "inference_active", "vram_used_mb")
    )
    with patch.object(lab_jobs, "can_train", return_value=True):
        i, _ = queued(e)
    e.db.execute("INSERT INTO lab_leases VALUES('local-cpu',?,1,1)", (i,))
    assert lab_api.nodes(e, "demo")[0]["lease"] == i
    assert i not in json.dumps(lab_api.nodes(e, "other"))
    with pytest.raises(hw.Busy), e.slot("BALANCED", task("check")):
        pytest.fail()
    assert rows(e)[0]["state"] == "STALE"


def test_encoder_receipt_and_disconnect_never_load_model():
    import socket

    from worker import local_encoder

    nonce = "a" * 32
    a, b = socket.socketpair()
    with a, b, patch.object(local_encoder, "infer", side_effect=AssertionError):
        a.sendall(json.dumps({"op": "barrier-v1", "nonce": nonce}).encode() + b"\n")
        local_encoder.process(b, None)
        assert json.loads(a.recv(1024)) == {"idle": nonce}
        a.sendall(b'{"op":"barrier-v1","nonce":"short"}\n')
        with pytest.raises(ValueError):
            local_encoder.process(b, None)
    a, b = socket.socketpair()
    a.close()
    with (
        b,
        patch.object(local_encoder, "verify"),
        patch.object(local_encoder.subprocess, "Popen", side_effect=AssertionError),
        pytest.raises(ValueError, match="disconnected"),
    ):
        local_encoder.infer(["fixture"], b)


@run
async def test_busy_housekeeping_does_not_trigger_cloud(e):
    from .test_local_order import setup

    setup(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(hw, "accelerated", side_effect=hw.Busy),
        patch.object(local_order.order_fallback, "enqueue", side_effect=AssertionError),
    ):
        await local_order.cycle(e)
        assert e.local_status["state"] == "BUSY"


@run
async def test_restore_cannot_replace_live_fence(e):
    from worker.store import Store

    other = Store(e.cfg.model_copy(update={"workspace_root": str(e.root / "other")}))
    token = hw.claim(e, "device-NPU", "NPU", "EMBEDDINGS", "fixture")
    hw.release(e, token, uncertain=True)
    with pytest.raises(ValueError, match="reconcile"):
        lab_backup.restrict_restored(e, other)
    assert rows(e)[0]["state"] == "VERIFYING"
    hw.release(e, token)
    e.db.execute("INSERT INTO units VALUES('unknown','fixture',0)")
    with pytest.raises(ValueError, match="reconcile"):
        lab_backup.restrict_restored(e, other)
    e.db.execute("DELETE FROM units")
    id = hw.reserve(e, "COMPILATION")
    hw.reserve(other, "GAMING")
    lab_backup.restrict_restored(e, other)
    assert rows(other)[0]["kind"] == "COMPILATION"
    hw.unreserve(other, id)
    other.db.close()


@run
async def test_daemon_start_does_not_stop_a_live_standalone_worker(e):
    from worker import ipc

    other = Engine(e.cfg, e.cwd)
    other.daemon = True
    with (
        e.slot("BALANCED", task("client")),
        patch.object(ipc, "reconcile_units", side_effect=AssertionError),
        pytest.raises(ValueError, match="busy"),
    ):
        await ipc.reconcile(other)
    other.db.close()


@run
async def test_training_reserves_next_turn_without_preempting_existing(e):
    from worker import routing

    e.register(e.cwd, "demo")
    other = Engine(e.cfg, e.cwd)
    with e.slot("BALANCED", task("first")):
        with patch.object(lab_jobs, "can_train", return_value=True):
            i, _ = queued(e)
        with other.slot("BALANCED", task("second")):
            assert len(rows(e)) == 2
        lab_capacity.configure(e, "AI_TRAINING", False)
        for n in range(10):
            with pytest.raises(hw.Busy), other.slot("BALANCED", task(str(n))):
                pytest.fail()
        assert rows(e)[0]["kind"] == "WORKSPACE" and not lab_jobs.pending(e)
        lab_capacity.configure(e, "DEVELOPMENT", False)
        e.db.execute("UPDATE lab_runs SET created=?", (time.time() - 125,))
        with pytest.raises(hw.Busy), other.slot("BALANCED", task("late")):
            pytest.fail()
    assert routing.ready(other)[0] == i
    other.db.close()


@run
async def test_inference_budget_and_npu_independent_of_normal_requests(e):
    async def encoder(_):
        assert lab_capacity.blocked(e) == "reserved"
        with (
            pytest.raises(hw.Busy),
            e.slot("BALANCED", task("llama"), workload="INFERENCE"),
        ):
            pytest.fail()
        with e.slot("BALANCED", task("command")):
            assert {r["device"] for r in rows(e)} == {"CPU", "NPU"}

    await hw.accelerated(e, encoder, [])
    with e.slot("BALANCED", task("llama"), workload="INFERENCE"):
        assert hw.reason(e, "NPU") == "busy"
        with pytest.raises(hw.Busy):
            await hw.accelerated(e, encoder, [])
    assert not rows(e)


@host
@run
async def test_standalone_without_stop_receipt_cannot_pass_test(e):
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
    assert not e.daemon
    with (
        patch.object(hw, "inactive", return_value=False),
        pytest.raises(runtime.Failure, match="uncertain"),
    ):
        await e.test(t["task_id"])
    current = e.task(t["task_id"])
    assert not current["tested"] and not current["approval"]
    assert rows(e)[0]["state"] == "VERIFYING" and not e.providers.stopped(current)
    await hw.reconcile(e)
    assert not rows(e) and e.providers.stopped(current)


@run
async def test_uncertain_device_does_not_starve_unrelated_cpu(e):
    with patch.object(lab_jobs, "can_train", return_value=True):
        queued(e)

    async def lost(payload):
        hw.sent(True)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        await hw.accelerated(e, lost, [])
    lab_capacity.configure(e, "AI_TRAINING", False)
    with e.slot("BALANCED", task("cpu")):
        assert not lab_jobs.pending(e) and len(rows(e)) == 2
    assert not lab_jobs.pending(e)
    assert rows(e)[0]["state"] == "VERIFYING"


@host
@run
async def test_timeout_stops_real_unit_and_releases_lane(e):
    args = runtime.base(e.cfg) + ["--remount-ro", "/", "/usr/bin/sleep", "10"]
    with e.slot("BALANCED", task("timed")):
        with pytest.raises(TimeoutError):
            await runtime.run(e.cfg, args, b"", 1024, 0.35)
        assert not e.db.execute("SELECT unit FROM units").fetchone()
    assert not rows(e)

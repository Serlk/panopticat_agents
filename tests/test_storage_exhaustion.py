"""Disposable WAL and real AF_UNIX workspace bridge. No model or host disk filling."""

import asyncio
import errno
import json
import os
import sqlite3
from unittest.mock import patch

import pytest

from worker import (
    delivery,
    dispatch,
    lab_backup,
    providers,
    runtime,
    task_outputs,
    trees,
)
from worker import lab_workloads as hw

from .test_lab_workloads import rows, task
from .test_proposals import setup
from .test_providers import Fake, configure
from .test_sqlite_full import events, full
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run, submit


async def request(sock, command):
    with runtime.bind_address(sock) as address:
        reader, writer = await asyncio.open_unix_connection(address)
    try:
        writer.write(json.dumps({"command": command}).encode() + b"\n")
        await writer.drain()
        return json.loads(await reader.readline())
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.parametrize("stage", ["snapshot", "output", "database"])
@pytest.mark.parametrize("outcome", ["success", "quota", "cancel_quota"])
def test_failed_workspace_operation_blocks_later_commands_and_summary(
    e, stage, outcome
):
    calls, responses = [], []
    fault = False

    async def offline(cfg, files, *, command, **kw):
        calls.append(command)
        return (
            files | {command: trees.encode(b"change")},
            {},
            {"code": 0, "output": command},
        )

    async def cli(cfg, sock, *args, **kwargs):
        nonlocal fault
        responses.append(await request(sock, "first.py"))
        fault = True
        responses.append(await request(sock, "lost.py"))
        fault = False
        responses.append(await request(sock, "later.py"))
        if outcome == "cancel_quota":
            e.cancel(e.all()[0]["task_id"])
        if outcome != "success":
            return 1, b"", b"quota exceeded"
        return 0, b'{"role":"assistant","content":"finished"}', b""

    write, output = dispatch.durable, task_outputs.stage

    def snapshot(path, data):
        if fault and stage == "snapshot":
            with patch.object(
                os, "fsync", side_effect=OSError(errno.ENOSPC, "private-sentinel")
            ):
                return write(path, data)
        return write(path, data)

    def log(*args):
        if fault and stage == "output":
            with patch.object(
                os, "fsync", side_effect=OSError(errno.EDQUOT, "private-sentinel")
            ):
                return output(*args)
        return output(*args)

    a, b = Fake("kimi", runtime.invoke), Fake("codex")
    configure(e, a, b)
    e.db.create_function("fail_edit", 0, lambda: fault and stage == "database")
    with (
        full(e, "fail_edit()"),
        patch.object(
            runtime, "carrier", side_effect=lambda cfg, folder, sock, sid: sock
        ),
        patch.object(runtime, "run", cli),
        patch.object(runtime, "offline", offline),
        patch.object(dispatch, "durable", snapshot),
        patch.object(task_outputs, "stage", log),
    ):
        t = asyncio.run(submit(e, provider="kimi"))
    assert calls == ["first.py", "lost.py"]
    assert responses[0]["code"] == 0
    assert responses[1:] == [{"error": "workspace operation refused"}] * 2
    expected = "CANCELLED" if outcome == "cancel_quota" else providers.WAIT
    assert t["status"] == expected and delivery.ambiguous(t)
    assert delivery.mark(t["attempts"][-1]) == "UNKNOWN"
    assert len(a.calls) == 1 and not b.calls
    assert t["changed"] == ["first.py"] and t["artifact_count"] == 1
    assert "private-sentinel" not in json.dumps(t) and not t.get("approval")
    assert e.providers.pool(a)["state"] == (
        "OPEN" if outcome != "success" else "CLOSED"
    )
    i = t["task_id"]
    assert events(e, i, "FILE_CHANGED") == events(e, i, "TOOL_COMPLETED") == 1
    assert not events(e, i, "REVIEW_REQUESTED") and not events(e, i, "TASK_COMPLETED")
    assert events(e, i, "LAB_ADAPTER_REPLY") == int(outcome == "success")
    before, after = e.data(t)
    assert trees.changed(before, after) == ["first.py"]
    assert not list(e.folder(i).glob(".output-*"))
    assert not list(e.folder(i).glob("tmp*"))
    with pytest.raises(ValueError):
        e.apply(i, t["result_revision"])
    assert not (e.cwd / "first.py").exists()


@run
async def test_proposal_disk_quota_after_reply(e):
    setup(e, [{"op": "create", "path": "result.py", "after": "pass"}])
    original = dispatch.durable

    def write(path, data):
        if b"result.py" in data:
            raise OSError(errno.EDQUOT, "private-sentinel")
        original(path, data)

    with patch.object(dispatch, "durable", write):
        t = await submit(e, provider="codex")
    assert t["status"] == providers.WAIT and delivery.ambiguous(t)
    assert t["base_hash"] == t["result_revision"] and not t["authors"]
    assert events(e, t["task_id"], "LAB_ADAPTER_REPLY") == 1
    assert e.providers.choose(t) == (None, "uncertain")


@run
async def test_monitor_recovers_after_reply_and_slot_release_both_fail(e):
    e.cfg.max_parallel_tasks = 1
    active = False

    async def answer(*args):
        nonlocal active
        active = True
        return "sid", {"summary": "done"}, 1

    a, b = Fake("kimi", answer), Fake("codex")
    configure(e, a, b)
    e.db.create_function("during_reply", 0, lambda: active)
    monitor = None
    tick = asyncio.Event()
    real = hw.reconcile

    async def observe(engine):
        await real(engine)
        tick.set()

    with patch.object(hw, "reconcile", observe):
        try:
            with full(e, "during_reply()", workload_events=("DELETE",)):
                t = await submit(e, provider="kimi", kind="research")
                i = t["task_id"]
                assert t["status"] == "RUNNING" and i in e.unsent
                token = e.cpu_retirements["slot-0"]
                assert token not in e.workload_tokens and not e.reserved
                e.db.execute("UPDATE lab_workloads SET heartbeat=1")
                monitor = asyncio.create_task(e._monitor_workers())
                await asyncio.wait_for(tick.wait(), 2)
                assert not monitor.done() and e.cpu_retirements["slot-0"] == token
                assert rows(e)[0]["state"] == "VERIFYING"
                with pytest.raises(ValueError):
                    lab_backup.require_idle(e)
                with (
                    pytest.raises(ValueError, match="busy"),
                    e.slot("BALANCED", task("blocked")),
                ):
                    pytest.fail("leased twice")
                tick.clear()
            await asyncio.wait_for(tick.wait(), 7)
            assert not monitor.done() and not e.cpu_retirements and not rows(e)
            assert not e.unsent and delivery.ambiguous(e.get(i))
            assert e.get(i)["status"] == providers.WAIT
            assert len(a.calls) == 1 and not b.calls
            with e.slot("BALANCED", task("next")):
                assert rows(e)[0]["state"] == "ACTIVE"
        finally:
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)


@run
async def test_uncertain_device_and_cpu_remain_fenced_during_full(e):
    async def cancelled(payload):
        hw.sent(True)
        raise asyncio.CancelledError

    with full(e, "0", workload_events=("UPDATE",)):
        with e.slot("BALANCED", task("cpu")):
            hw.heartbeat(e)
        with pytest.raises(asyncio.CancelledError):
            await hw.accelerated(e, cancelled, None)
        assert e.npu_retirement[1] and rows(e)[0]["state"] == "VERIFYING"
        with pytest.raises(hw.Busy):
            await hw.accelerated(e, cancelled, None)
        await hw.reconcile(e)
        assert e.npu_retirement and not e.workload_tokens
    with patch.object(hw, "encoder_drained", return_value=False):
        await hw.reconcile(e)
        assert not e.npu_retirement and rows(e)[0]["state"] == "VERIFYING"
    with patch.object(hw, "encoder_drained", return_value=True):
        await hw.reconcile(e)
    assert not rows(e)


@run
async def test_quota_and_unknown_delivery_survive_full_until_settlement(e):
    active = False

    async def quota(*args):
        nonlocal active
        active = True
        raise runtime.Failure("quota")

    a, b = Fake("kimi", quota), Fake("codex")
    shared = Fake("peer", pool=a.pool)
    configure(e, a, b, shared)
    e.db.create_function("after_refusal", 0, lambda: active)
    with full(e, "after_refusal()"):
        t = await submit(e, provider="kimi", kind="research")
        i = t["task_id"]
        assert i in e.unsent
        assert not e.providers.usable(a) and not e.providers.usable(shared)
        assert e.providers.usable(b)
        e._retire_unsent()
        assert i in e.unsent
    e._retire_unsent()
    e._retire_unsent()
    assert not e.unsent and e.providers.pool(a)["reason"] == "quota"
    assert e.providers.pool(shared)["state"] == "OPEN"
    assert events(e, i, "QUOTA_EXCEEDED") == 1
    assert delivery.ambiguous(e.get(i))
    e.providers.tick()
    assert not e.live and len(a.calls) == 1 and not b.calls and not shared.calls


@host
@run
async def test_inner_workspace_exhaustion_cannot_publish_success(e):
    # Tighten only the ephemeral mount. The source fixture is larger than one page.
    base = runtime.base
    failures = []

    def small_workspace(*args, **kwargs):
        config = base(*args, **kwargs)
        idx = config.index("/work")
        assert config[idx - 1] == "--tmpfs" and config[idx - 3] == "--size"
        config[idx - 2] = "4096"
        return config

    async def ignore_refusal(cfg, folder, prompt, sid, execute):
        try:
            await execute("true")
        except runtime.Failure as exc:
            failures.append(exc.reason)
        return "sid", {"summary": "done"}, 1

    # Populate only the disposable Git fixture.
    (e.cwd / "fixture.txt").write_text("bounded input\n" * 1024)
    trees.git(e.cwd, "add", "fixture.txt")
    trees.git(
        e.cwd,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        "input",
    )
    a, b = Fake("kimi", ignore_refusal), Fake("codex")
    configure(e, a, b)
    with patch.object(runtime, "base", small_workspace):
        t = await submit(e, provider="kimi", kind="research")
    assert failures == ["sandbox"]
    assert t["status"] == providers.WAIT and delivery.ambiguous(t)
    assert len(a.calls) == 1 and not b.calls
    assert not e.db.execute("SELECT 1 FROM units").fetchone()
    assert not rows(e) and not events(e, t["task_id"], "TASK_COMPLETED")


@run
async def test_standalone_cleanup_must_confirm_capacity(e):
    with (
        full(e, "0", workload_events=("DELETE",)),
        pytest.raises(sqlite3.OperationalError) as fault,
        hw.worker(e, "slot-0", "external", "TEST", external_project="demo"),
    ):
        pass
    assert fault.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    assert rows(e) and not getattr(e, "cpu_retirements", None)
    await hw.reconcile(e, startup=True)
    assert not rows(e)


@host
@pytest.mark.parametrize("quota", [True, False])
def test_unit_retirement_full_preserves_refusal_but_never_success(e, quota):
    asyncio.run(unit_retirement_full(e, quota))


async def unit_retirement_full(e, quota):
    reply = json.dumps({"role": "assistant", "content": "done"})
    command = "sys.exit('quota exceeded')" if quota else f"print({reply!r})"

    def carrier(cfg, folder, sock, sid):
        return runtime.base(cfg, carrier=True) + [
            "--remount-ro",
            "/",
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            "import sys; sys.stdin.read(); " + command,
        ]

    a = Fake("kimi", runtime.invoke)
    configure(e, a)
    with full(e, "0") as pressure, patch.object(runtime, "carrier", carrier):
        e.db.execute(f"""CREATE TEMP TRIGGER fail_unit BEFORE DELETE ON main.units
            BEGIN INSERT INTO pressure VALUES(zeroblob({pressure})); END""")
        try:
            t = await submit(e, provider="kimi", kind="research")
            if quota:
                assert e.providers.pool(a)["reason"] == "quota"
            else:
                assert delivery.ambiguous(t) and t["status"] == providers.WAIT
            assert not events(e, t["task_id"], "TASK_COMPLETED")
            assert events(e, t["task_id"], "QUOTA_EXCEEDED") == int(quota)
            assert not e.providers.stopped(t) and rows(e)[0]["state"] == "VERIFYING"
            await hw.reconcile(e)
            assert not e.providers.stopped(t) and len(a.calls) == 1
        finally:
            e.db.execute("DROP TRIGGER fail_unit")
    await hw.reconcile(e)
    assert e.providers.stopped(t) and not rows(e) and len(a.calls) == 1


@run
async def test_monitor_continues_after_capacity_failure_outside_cleanup(e):
    from worker import strata_lease

    active = asyncio.Event()
    calls = 0

    def heartbeat(service):
        nonlocal calls
        calls += 1
        if calls == 1:
            active.set()
            service.db.execute("INSERT INTO pressure VALUES(zeroblob(?))", (size,))
        active.set()

    with patch.object(strata_lease, "heartbeat", heartbeat):
        monitor = asyncio.create_task(e._monitor_workers())
        try:
            with full(e, "0") as size:
                await asyncio.wait_for(active.wait(), 2)
                assert not monitor.done()
                active.clear()
            await asyncio.wait_for(active.wait(), 7)
            assert not monitor.done() and calls == 2
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)


@host
@run
async def test_inner_truncated_utf8_preserves_command_exit_and_readonly(e):
    e.cfg.max_output_size = 16384
    # 16,383 ASCII bytes followed by a two-byte code point split at 16 KiB.
    command = """python3 -c 'import sys;sys.stdout.buffer.write(b"!"*16383+bytes([208,144]))'; exit 7"""
    files, meta, reply = await runtime.offline(
        e.cfg, {}, command=command, readonly=True
    )
    assert (
        not files
        and not meta
        and reply == {"code": 7, "output": "!" * 16383 + "\ufffd"}
    )


@host
@pytest.mark.parametrize("failure", ["memory", "killed"])
def test_failed_isolated_process_cannot_replay_or_publish(e, failure):
    # Only the disposable child's own address space is constrained. No host OOM.
    script = {
        "memory": """
import resource,sys
sys.stdin.read()
resource.setrlimit(resource.RLIMIT_AS,(32*1024**2,)*2)
try:
    bytearray(48*1024**2)
except MemoryError:
    sys.exit(71)
sys.exit(72)
""",
        "killed": "import os,sys,signal;sys.stdin.read();os.kill(os.getpid(),signal.SIGKILL)",
    }[failure]

    def carrier(cfg, folder, sock, sid):
        return runtime.base(cfg, carrier=True) + [
            "--remount-ro",
            "/",
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            script,
        ]

    a, b = Fake("kimi", runtime.invoke), Fake("codex")
    configure(e, a, b)
    with patch.object(runtime, "carrier", carrier):
        t = asyncio.run(submit(e, provider="kimi", kind="research"))
    assert delivery.ambiguous(t) and t["status"] == providers.WAIT
    detail = t["attempts"][-1]["kimi_diagnostic"]
    assert detail["stage"] == "EXIT" and detail["code"] != 0
    if failure == "memory":
        assert detail["code"] == 71
    assert not rows(e) and e.providers.stopped(t)
    assert not events(e, t["task_id"], "TASK_COMPLETED")
    assert len(a.calls) == 1 and not b.calls

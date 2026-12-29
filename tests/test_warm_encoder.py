"""One real local stream with an offline process double. No production service."""

import asyncio
import base64
import json
import os
import socket
import struct
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import patch

import pytest

from worker import (
    lab_capacity,
    local_order,
    memory,
    policy,
    semantic_queue,
    warm_encoder,
)
from worker import lab_workloads as hw
from worker import local_encoder as enc

from .test_system import e as e  # noqa: PLC0414
from .test_system import run

BLOB = struct.pack("<256f", 1, *([0] * 255))
SCOPE = ("demo", "panel", "rev1", "pin", "encoder", "profile")


def state(e):
    return [r[0] for r in e.db.execute("SELECT state FROM lab_workloads")]


async def allowed():
    return None


async def query(e, text="example", scope=SCOPE, guard=allowed, priority=0):
    return await semantic_queue.execute(
        e,
        [{"task": "query", "text": text}],
        scope=scope,
        guard=guard,
        priority=priority,
    )


@asynccontextmanager
async def fixture(e, *, bad_close=False, legacy=False, slow=False):
    e.daemon = True
    e.cfg.local_order = True
    e.cfg.npu_warm_seconds = 1
    log = []
    workers = []
    cg = e.root / "group"
    cg.mkdir()
    (cg / "memory.peak").write_text("1234567")
    (cg / "cgroup.procs").write_text(str(os.getpid()))
    entered = asyncio.Event()
    release = asyncio.Event()

    @contextmanager
    def model(_):
        log.append("start")
        try:
            yield object()
        finally:
            log.append("stop")

    def evaluate(req, client, proc):
        log.append([r["text"] for r in req["inputs"]])
        return {
            "revision": enc.REVISION,
            "vectors": [base64.b64encode(BLOB).decode()] * len(req["inputs"]),
        }

    def handle(peer):
        with peer:
            try:
                if legacy:
                    with peer.makefile("rb") as stream:
                        log.append(set(json.loads(stream.readline())))
                    return
                enc.process(peer, cg)
            except (OSError, ValueError):
                return

    original = enc.send

    def send(client, msg):
        if "idle" in msg:
            assert log[-1] == "stop" or not log
            if bad_close:
                msg = msg | {"idle": "bad"}
        original(client, msg)

    async def connect():
        sock, peer = socket.socketpair()
        workers.append(asyncio.create_task(asyncio.to_thread(handle, peer)))
        read, write = await asyncio.open_unix_connection(sock=sock, limit=49152)
        if slow:
            old = read.readline

            async def delay():
                result = await old()
                if b'"batch"' in result:
                    entered.set()
                    await release.wait()
                return result

            read.readline = delay
        return read, write

    with (
        patch.object(warm_encoder, "connect", connect),
        patch.object(enc, "model", model),
        patch.object(enc, "evaluate", evaluate),
        patch.object(enc, "send", send),
    ):
        try:
            yield log, entered, release
        finally:
            release.set()
            await e.close()
            await asyncio.wait_for(asyncio.gather(*workers), 3)


def test_config(e):
    data = e.cfg.model_dump()
    data.pop("npu_warm_seconds")
    assert policy.Settings.model_validate(data).npu_warm_seconds == 0
    for n in (False, True, -1, 11, 0.5, "1", None):
        with pytest.raises(ValueError):
            policy.Settings.model_validate(data | {"npu_warm_seconds": n})
    assert (
        policy.Settings.model_validate(data | {"npu_warm_seconds": 10}).npu_warm_seconds
        == 10
    )


@run
async def test_reuse_and_shutdown(e):
    async with fixture(e) as (log, _, _):
        assert await query(e) == [BLOB]
        assert state(e) == ["ACTIVE"] and local_order.NPU.locked()
        with pytest.raises(ValueError, match="busy"):
            hw.reserve(e, "GAMING")
        with pytest.raises(hw.Busy), hw.npu_lock(e):
            pass
        assert await query(e, "two") == [BLOB]
        assert log == ["start", ["example"], ["two"]]
        stats = warm_encoder.report(e, "demo")
        assert stats["first"] == stats["reused"] == 1 and stats["first_ms"] > 0
        assert "first" not in warm_encoder.report(e, "other")
    assert log[-1] == "stop" and not state(e) and not local_order.NPU.locked()


@run
async def test_boundaries(e):
    async with fixture(e) as (log, _, _):
        for ix in range(6):
            scope = tuple("new" if j == ix else value for j, value in enumerate(SCOPE))
            assert await query(e, scope=scope) == [BLOB]
        assert log.count("start") == 6 and log.count("stop") == 5
        with patch.object(memory, "embed", return_value=[BLOB]) as cold:
            for scope, priority in [
                (None, 0),
                (SCOPE, 2),
                (("demo", "launcher", *SCOPE[2:]), 0),
            ]:
                await query(e, scope=scope, priority=priority)
            assert cold.await_count == 3
        assert log.count("stop") == 6


@run
async def test_incomplete_receipt_fences_hardware(e):
    async with fixture(e, bad_close=True):
        assert await query(e) == [BLOB]
    assert state(e) == ["VERIFYING"]
    with pytest.raises(hw.Busy):
        await hw.accelerated(e, memory.embed, [])
    with (
        patch.object(hw, "inactive", return_value=True),
        patch.object(local_order, "exchange", return_value={}),
    ):
        await hw.reconcile(e)
    assert state(e) == ["VERIFYING"]


@run
async def test_cancellation_after_dispatch(e):
    async with fixture(e, slow=True) as (_, entered, _release):
        req = asyncio.create_task(query(e))
        await asyncio.wait_for(entered.wait(), 2)
        req.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req
    assert state(e) == ["VERIFYING"]


@run
async def test_legacy_rejects_before_text(e):
    async with fixture(e, legacy=True) as (log, _, _):
        with pytest.raises(ValueError):
            await query(e, "private")
        assert log == [{"op", "nonce"}] and not state(e)
        assert warm_encoder.report(e, "demo")["cooldown"]
        with patch.object(memory, "embed", return_value=[BLOB]) as cold:
            assert await query(e, "later") == [BLOB]
            assert cold.await_count == 1


@run
async def test_guard_during_warm_session(e):
    async def reject():
        raise ValueError("revoked")

    async with fixture(e) as (log, _, _):
        assert await query(e) == [BLOB]
        with pytest.raises(ValueError, match="revoked"):
            await query(e, "not permitted", guard=reject)
    assert log == ["start", ["example"], "stop"]
    assert not state(e)


@run
async def test_idle_limit(e):
    async with fixture(e) as (log, _, _):
        await query(e)
        await asyncio.wait_for(asyncio.shield(e.semantic_owner), 2.5)
        assert log[-1] == "stop" and not state(e)
        assert await query(e) == [BLOB]
        assert log.count("start") == 2


@run
async def test_frame_limit(e):
    async with fixture(e) as (log, _, _):
        for i in range(9):
            assert await query(e, str(i)) == [BLOB]
        assert log.count("start") == 2
    assert log.count("stop") == 2


@run
async def test_drain_not_bypassed(e):
    async with fixture(e) as (log, _, _):
        await query(e)
        lab_capacity.configure(e, "DEVELOPMENT", True)
        with pytest.raises(hw.Busy):
            await query(e, "denied")
    assert log == ["start", ["example"], "stop"] and not state(e)


@run
async def test_shutdown_awaits_running_reply(e):
    async with fixture(e, slow=True) as (log, entered, release):
        req = asyncio.create_task(query(e))
        await asyncio.wait_for(entered.wait(), 2)
        closing = asyncio.create_task(e.close())
        with pytest.raises(asyncio.CancelledError):
            await req
        assert not closing.done() and state(e) == ["ACTIVE"]
        release.set()
        await asyncio.wait_for(closing, 2)
    assert log[-1] == "stop" and not state(e)


@run
async def test_mode_change_inside_guard(e):
    async def hold():
        lab_capacity.configure(e, "GAMING", False)

    async with fixture(e) as (log, _, _):
        await query(e)
        with pytest.raises(ValueError, match="ended"):
            await query(e, "denied", guard=hold)
    assert log == ["start", ["example"], "stop"] and not state(e)


@run
async def test_dispatch_requires_matching_token(e):
    async with fixture(e) as (log, _, _):
        await query(e)
        assert not hw.reason(e, "NPU", continuing=next(iter(e.workload_tokens)))
        assert hw.reason(e, "NPU", continuing="not-owned") == "lost lease"
        assert hw.reason(e, "NPU") == "busy"
        e.db.execute("UPDATE lab_workloads SET state='VERIFYING'")
        assert (
            hw.reason(e, "NPU", continuing=next(iter(e.workload_tokens)))
            == "lost lease"
        )
    assert log == ["start", ["example"], "stop"]


@run
async def test_hot_disable_prevents_frame(e):
    async def disable():
        e.cfg.npu_warm_seconds = 0

    async with fixture(e) as (log, _, _):
        await query(e)
        with pytest.raises(ValueError, match="ended"):
            await query(e, "denied", guard=disable)
    assert log == ["start", ["example"], "stop"] and not state(e)


@run
async def test_remaining_child_blocks_ack(e):
    async with fixture(e):
        assert await query(e) == [BLOB]
        (e.root / "group" / "cgroup.procs").write_text(f"{os.getpid()}\n1111111\n")
    assert state(e) == ["VERIFYING"]

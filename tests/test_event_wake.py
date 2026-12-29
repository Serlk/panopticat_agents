"""SQLite is authoritative. Signals only wake SSE readers on this engine."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from worker.center import event_stream
from worker.engine import Engine

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def subscribe(e, role="read", after=0):
    entry = {"expires": time.time() + 30, "role": role}
    client = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    return entry, event_stream(e, client, entry, after)


async def receive(stream):
    return await asyncio.wait_for(anext(stream), 1)


def decode(frame):
    return json.loads(frame.split("data: ", 1)[1])


@run
async def test_all_subscribers_wake_and_replay_by_id(e):
    _, public = subscribe(e)
    _, owner = subscribe(e, "control")
    for stream in (public, owner):
        assert await receive(stream) == ": heartbeat\n\n"
    wake = e.event_wake()
    # One client has started waiting, the other is still sending a heartbeat.
    waiting = asyncio.create_task(receive(public))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    with e.transaction():
        e.emit("LAB_EXAMPLE", project="demo", payload={"replay": {"secret": "fixture"}})
        e.emit("TASK_UPDATED", project="demo", key="once")
        e.emit("TASK_UPDATED", project="demo", key="once")
    assert wake.is_set() and not e.event_wake().is_set()
    first, second = e.events()
    assert await waiting == f"id: {first['event_id']}\n\n"
    assert decode(await receive(owner)) == first
    assert "secret" not in str(first)
    for stream in (owner, public):
        assert decode(await receive(stream)) == second
        assert await receive(stream) == ": heartbeat\n\n"
        await stream.aclose()
    _, again = subscribe(e, after=first["event_id"])
    assert decode(await receive(again)) == second
    assert await receive(again) == ": heartbeat\n\n"
    await again.aclose()


@run
async def test_no_provisional_event_or_expired_session(e):
    session, stream = subscribe(e, "control")
    assert await receive(stream) == ": heartbeat\n\n"
    e.db.execute("BEGIN IMMEDIATE")
    try:
        e.emit("PROVISIONAL")
        assert await receive(stream) == ": heartbeat\n\n"
    finally:
        e.db.rollback()
    e.emit("CONFIRMED")
    e.emit("PRIVATE")
    assert decode(await receive(stream))["event_type"] == "CONFIRMED"
    session["expires"] = 0
    with pytest.raises(StopAsyncIteration):
        await receive(stream)
    assert [r["event_type"] for r in e.events()] == ["CONFIRMED", "PRIVATE"]


@run
async def test_cancel_does_not_consume_signal_or_stop_other_client(e):
    _, first = subscribe(e)
    _, second = subscribe(e)
    for stream in (first, second):
        assert await receive(stream) == ": heartbeat\n\n"
    stopped = asyncio.create_task(anext(first))
    recipient = asyncio.create_task(receive(second))
    await asyncio.sleep(0.01)
    stopped.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopped
    e.emit("NEW_EVENT")
    assert decode(await recipient)["event_type"] == "NEW_EVENT"
    await second.aclose()


@run
async def test_other_connection_reconciled_without_local_notification(e):
    _, stream = subscribe(e)
    assert await receive(stream) == ": heartbeat\n\n"
    writer = Engine(e.cfg, e.cwd, existing=True)
    try:
        writer.emit("EXTERNAL")
        assert not e.event_wake().is_set()
        assert (
            decode(await asyncio.wait_for(anext(stream), 4))["event_type"] == "EXTERNAL"
        )
    finally:
        writer.db.close()
        await stream.aclose()

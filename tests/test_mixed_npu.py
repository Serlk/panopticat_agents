"""Cooperative foreground scheduling. No real encoder or provider is called."""

import asyncio
from unittest.mock import patch

import pytest
from worker import atlas, lab_workloads, local_order, memory, semantic_cache
from worker import semantic_queue as queue
from worker.embedding_profiles import CATALOG

from .test_local_order import setup as order_setup
from .test_memory import vector
from .test_shadow_links import snapshot
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def rows(n=25):
    return [{"text": str(i), "task": "document"} for i in range(n)]


async def valid():
    pass


def pending(e, label, priority):
    return asyncio.create_task(
        queue.execute(e, [{"text": label, "task": "query"}], priority=priority)
    )


@run
async def test_two_reserved_slots_and_no_loss(e):
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def device(items):
        calls.append(items[0]["text"])
        started.set()
        await release.wait()
        return [items[0]["text"]]

    with patch.object(memory, "embed", side_effect=device):
        head = pending(e, "first", 2)
        await started.wait()
        queued = [pending(e, str(n), 2) for n in range(9)]
        await asyncio.sleep(0)
        with pytest.raises(lab_workloads.Busy):
            await pending(e, "extra", 2)
        with pytest.raises(lab_workloads.Busy):
            await pending(e, "extra", 1)
        fresh = [pending(e, x, 0) for x in ("search", "lookup")]
        await asyncio.sleep(0)
        assert len(e.semantic_queue) == 12
        with pytest.raises(lab_workloads.Busy):
            await pending(e, "overflow", 0)
        release.set()
        await asyncio.gather(head, *queued, *fresh)
    assert calls == ["first", "search", "lookup", *map(str, range(9))]
    assert not e.semantic_queue


@run
async def test_foreground_arrives_during_guard(e):
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def guard():
        calls.append("guard")
        started.set()
        await release.wait()

    async def device(items):
        calls.append(items[0]["text"])
        return [vector()]

    with patch.object(memory, "embed", side_effect=device):
        low = asyncio.create_task(queue.execute(e, rows(1), guard=guard, priority=2))
        await started.wait()
        high = pending(e, "explicit", 0)
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.gather(low, high) == [[vector()], [vector()]]
    assert calls == ["guard", "explicit", "guard", "0"]


@run
async def test_yield_recheck_and_exact_order(e):
    start, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def guard():
        calls.append("guard")

    def final():
        calls.append("send")

    async def device(items):
        state = lab_workloads.DEVICE.get()
        if "before_send" in state:
            state["before_send"]()
        calls.append(len(items))
        start.set()
        await release.wait()
        return [r["text"] for r in items]

    with patch.object(memory, "embed", side_effect=device):
        low = asyncio.create_task(
            queue.execute(
                e, rows(), guard=guard, priority=2, before_send=final, sliceable=True
            )
        )
        await start.wait()
        high = pending(e, "search", 0)
        await asyncio.sleep(0)
        release.set()
        assert await high == ["search"]
        assert await low == [str(i) for i in range(25)]
    assert calls == ["guard", "send", 16, 1, "guard", "send", 9]
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()


@run
async def test_cancel_between_quanta_does_not_cancel_foreground(e):
    entered, go, interactive, done = (asyncio.Event() for _ in range(4))
    calls = []

    async def device(items):
        calls.append(len(items))
        if len(items) == 1:
            interactive.set()
            await done.wait()
        else:
            entered.set()
            await go.wait()
        return [vector()] * len(items)

    with patch.object(memory, "embed", side_effect=device):
        low = asyncio.create_task(
            queue.execute(e, rows(), guard=valid, priority=2, sliceable=True)
        )
        await entered.wait()
        high = pending(e, "high", 0)
        await asyncio.sleep(0)
        go.set()
        await interactive.wait()
        low.cancel()
        with pytest.raises(asyncio.CancelledError):
            await low
        done.set()
        assert await high == [vector()]
    assert calls == [16, 1]
    assert (
        not e.semantic_queue
        and not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    )


@run
async def test_partial_never_cached_on_revocation(e):
    t, _, pin, _ = await snapshot(e)
    atlas.interactive(e)
    seen = []

    def verify():
        if seen:
            raise ValueError("revoked")

    async def device(items):
        seen.append(len(items))
        return [vector()] * len(items)

    with (
        patch.object(memory, "embed", side_effect=device),
        pytest.raises(ValueError, match="revoked"),
    ):
        await semantic_cache.vectors(
            e,
            "demo",
            pin,
            t["base_revision"],
            "title",
            rows(24),
            scope="shadow:tasks-v2:kimi",
            profile=CATALOG["task-similarity"],
            verify=verify,
            symmetric=True,
        )
    assert seen == [16] and not e.query_vectors
    stats = semantic_cache.report(e, "demo", pin, t["base_revision"])
    assert stats["discarded"] == 16 and stats["shadow"]["segments"] == 1
    assert stats["interactive"]["p50_ms"] is None
    assert not e.semantic_queue
    assert e.db.execute("SELECT failed FROM semantic_totals").fetchone()[0] == 1


@run
async def test_unrelated_protocols_and_idle_unchanged(e):
    t, _, pin, _ = await snapshot(e)
    seen = []

    async def device(items):
        seen.append(len(items))
        return [vector()] * len(items)

    async def query(scope):
        return await semantic_cache.vectors(
            e,
            "demo",
            pin,
            t["base_revision"],
            "title",
            rows(24),
            scope=scope,
            profile=CATALOG["generic"],
        )

    with patch.object(memory, "embed", side_effect=device):
        await query("shadow:kimi")
        atlas.interactive(e)
        await query("panel")
        await queue.execute(e, rows(32), priority=2, guard=valid)
        await query("shadow:codex")
        assert (await query("shadow:codex"))[1]
    assert seen == [25, 25, 32, 16, 9]
    stats = semantic_cache.report(e, "demo", pin, t["base_revision"])
    assert stats["requests"] == 3 and stats["shadow"]["segments"] == 3
    assert stats["interactive"]["segments"] == 1 and not stats["discarded"]
    assert stats["interactive"]["p95_ms"] >= 0
    assert not semantic_cache.report(e, "other", pin, t["base_revision"])["requests"]
    assert not semantic_cache.report(e, "demo", None, t["base_revision"])["requests"]
    assert not semantic_cache.report(e, "demo", pin, "other")["requests"]
    assert not e.semantic_queue


@run
async def test_no_direct_order_in_handoff_gap(e):
    order_setup(e)
    e.semantic_queue = [object()]
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(local_order, "encode", side_effect=AssertionError),
    ):
        await local_order.cycle(e)
    assert not e.all()


@run
async def test_no_empty_or_unguarded_quantum(e):
    with pytest.raises(ValueError):
        await queue.execute(e, [], guard=valid, priority=2, sliceable=True)
    with pytest.raises(ValueError):
        await queue.execute(e, rows(), priority=2, sliceable=True)
    with pytest.raises(ValueError):
        await queue.execute(e, rows(), guard=valid, priority=0, sliceable=True)


@run
async def test_two_foreground_calls_use_window_before_resume(e):
    t, _, pin, _ = await snapshot(e)
    atlas.interactive(e)
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def device(items):
        calls.append(len(items))
        started.set()
        await release.wait()
        return [vector()] * len(items)

    def window(_):
        if len(calls) >= 3:
            raise TimeoutError("insufficient shadow dispatch window")

    with (
        patch.object(memory, "embed", side_effect=device),
        patch.object(semantic_cache, "check_window", side_effect=window),
    ):
        low = asyncio.create_task(
            semantic_cache.vectors(
                e,
                "demo",
                pin,
                t["base_revision"],
                "title",
                rows(24),
                scope="shadow:codex",
                profile=CATALOG["generic"],
            )
        )
        await started.wait()
        users = [pending(e, word, 0) for word in ("first", "second")]
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.gather(*users) == [[vector()], [vector()]]
        with pytest.raises(TimeoutError, match="dispatch window"):
            await low
        assert calls == [16, 1, 1] and not e.query_vectors
        assert await pending(e, "next", 0) == [vector()]
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    assert not e.semantic_queue


def test_window_has_cold_margin():
    with patch.object(semantic_cache.time, "monotonic", return_value=111):
        semantic_cache.check_window(100)
        with pytest.raises(TimeoutError):
            semantic_cache.check_window(99)


@run
async def test_timeout_after_second_send_keeps_hardware_fence(e):
    calls = []

    async def device(items):
        calls.append(len(items))
        if len(calls) == 2:
            lab_workloads.sent(True)
            raise TimeoutError
        return [vector()] * len(items)

    with patch.object(memory, "embed", side_effect=device):
        with pytest.raises(TimeoutError):
            await queue.execute(e, rows(), priority=2, sliceable=True, guard=valid)
        with pytest.raises(lab_workloads.Busy):
            await pending(e, "next", 0)
    assert calls == [16, 9] and not e.semantic_queue
    assert e.db.execute("SELECT state FROM lab_workloads").fetchone()[0] == "VERIFYING"


def test_recent_telemetry_has_bounded_scope_and_no_payload(e):
    def record(project, i):
        namespace = semantic_cache.vector_namespace(
            project, "panel", "rev", "pin", CATALOG["generic"]
        )
        semantic_cache.observe(
            e, namespace, {"waits": [i], "refused": i == 14, "private": "unused"}, 0
        )

    for i in range(130):
        record("demo", i)
    report = semantic_cache.report(e, "demo", "pin", "rev")
    assert report["requests"] == report["limit"] == 128 and report["refused"] == 1
    assert report["interactive"] == {"segments": 128, "p50_ms": 65, "p95_ms": 123}
    assert "unused" not in repr(e.semantic_windows)
    for i in range(32):
        record(str(i), i)
    assert len(e.semantic_windows) == 32
    assert not semantic_cache.report(e, "demo", "pin", "rev")["requests"]

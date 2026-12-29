"""No device or remote project. Exercise real FastMCP, the queue and lease."""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import (
    atlas,
    briefing,
    index_versions,
    ipc,
    lab_workloads,
    local_order,
    mcp_embeddings,
    memory,
    semantic_queue,
    usage,
)

from .test_atlas import setup
from .test_context_delta import chat
from .test_file_view import commit
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


class Barrier:
    def __init__(self):
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.stopped = asyncio.Event()
        self.calls = 0
        self.error = False

    async def __call__(self, rows):
        self.calls += 1
        self.started.set()
        try:
            await self.finish.wait()
            if self.error:
                raise RuntimeError("offline")
            return await fake(rows)
        finally:
            self.stopped.set()


async def waiters(e, n):
    async with asyncio.timeout(4):
        while sum(r.subscribers for r in e.semantic_queue) != n:
            await asyncio.sleep(0.005)


async def init(e):
    setup(e)
    assert e.cfg.mcp_embedding_policy == "standard"
    e.cfg.mcp_embedding_policy = "share"
    await atlas.refresh(e, "demo")


async def lookup(e, query="add"):
    return await briefing.lookup(e, "demo", query, "context", True, 5)


@host
@run
async def test_two_mcp_clients_late_join_separate_receipts(e):
    await init(e)
    a = chat(e)
    b = chat(e, "second-session", "second-turn")
    sock = e.root / "local.sock"
    barrier = Barrier()

    async def read(ref, prev=None):
        opts = {"chat_ref": ref, "level": "standard"}
        if prev:
            opts["previous_receipt"] = prev
        return await ipc.call(
            "memory_search",
            {
                "query": "add",
                "action": "context",
                "semantic": True,
                "limit": 5,
                "context_options": opts,
            },
        )

    with (
        patch.object(Path, "cwd", return_value=e.cwd),
        patch.object(ipc, "address", return_value=sock),
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=barrier),
    ):
        async with await ipc.listen(e, sock, reload=False):
            first = asyncio.create_task(read(a))
            await barrier.started.wait()
            second = asyncio.create_task(read(b))
            await waiters(e, 2)
            assert len(e.semantic_queue) == 1 and lab_workloads.occupied(e, "NPU")
            barrier.finish.set()
            one, two = await asyncio.gather(first, second)
            assert sorted([one["mode"], two["mode"]]) == ["NPU", "SHARED"]
            assert (
                one["untrusted_matches"] == two["untrusted_matches"]
                and one["untrusted_matches"]
            )
            receipt = one["context"]["receipt"]
            assert receipt != two["context"]["receipt"]
            again = await read(b, receipt)
            assert again["context"]["receipt_status"] == "reset"
            assert (
                again["mode"] == "CACHE"
                and again["untrusted_matches"] == two["untrusted_matches"]
            )
            assert not (await read(a, receipt))["untrusted_matches"]
            assert len(e.rag_pairs) == 1 and barrier.calls == 1
            assert not lab_workloads.occupied(e, "NPU")
            assert list(
                map(
                    tuple,
                    e.db.execute(
                        "SELECT local,length(tag),sum(n) FROM rag_patterns WHERE surface='mcp' GROUP BY local,length(tag)"
                    ),
                )
            ) == [(1, 0, 4)]
            [row] = usage.rag_report(e, [])
            assert (row["shared"], row["npu"], row["cache"], row["mcp"]) == (1, 1, 2, 4)


@host
@run
async def test_cancel_first_or_last_and_failure(e):
    await init(e)
    for scenario in ("leader", "follower", "both", "failure", "shutdown"):
        e.rag_pairs = {}
        barrier = Barrier()
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", new=barrier),
        ):
            jobs = [asyncio.create_task(lookup(e))]
            await barrier.started.wait()
            jobs.append(asyncio.create_task(lookup(e)))
            await waiters(e, 2)
            if scenario == "shutdown":
                e.closing = True
                barrier.finish.set()
                await semantic_queue.close(e)
                await asyncio.gather(*jobs, return_exceptions=True)
            elif scenario == "failure":
                barrier.error = True
                barrier.finish.set()
                assert [v["mode"] for v in await asyncio.gather(*jobs)] == [
                    "OFFLINE",
                    "OFFLINE",
                ]
                assert not e.rag_pairs
            else:
                removed = jobs.pop(int(scenario == "follower"))
                removed.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await removed
                assert not barrier.stopped.is_set() and lab_workloads.occupied(e, "NPU")
                if scenario == "both":
                    jobs[0].cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await jobs[0]
                    assert not e.rag_pairs
                else:
                    barrier.finish.set()
                    assert (await jobs[0])["mode"] == "NPU"
            assert barrier.stopped.is_set() and barrier.calls == 1
            assert not e.semantic_queue and not lab_workloads.occupied(e, "NPU")


@host
@run
async def test_denial_on_epoch_commit_or_grant_change(e):
    await init(e)
    for scenario in ("epoch", "head", "permission"):
        await atlas.refresh(e, "demo")
        barrier = Barrier()
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", new=barrier),
        ):
            jobs = [asyncio.create_task(lookup(e)) for _ in range(2)]
            await barrier.started.wait()
            await waiters(e, 2)
            if scenario == "epoch":
                index_versions.bump(e.db, "demo", "original")
            elif scenario == "head":
                (e.cwd / "new.md").write_text("new revision")
                commit(e.cwd)
            else:
                e.cfg.allowed_projects["demo"].providers = ["kimi"]
            barrier.finish.set()
            values = await asyncio.gather(*jobs, return_exceptions=True)
            assert all(isinstance(v, ValueError) for v in values)
            assert not e.rag_pairs and not e.semantic_queue
            assert barrier.calls == 1


@host
@run
async def test_measure_only_and_exact_inputs(e):
    await init(e)
    for mode, same in (("standard", True), ("measure", True), ("share", False)):
        e.cfg.mcp_embedding_policy = mode
        e.rag_pairs = {}
        barrier = Barrier()
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", new=barrier),
        ):
            a = asyncio.create_task(lookup(e))
            await barrier.started.wait()
            b = asyncio.create_task(lookup(e, "add" if same else "add  "))
            await waiters(e, 2)
            assert len(e.semantic_queue) == 2
            barrier.finish.set()
            assert [v["mode"] for v in await asyncio.gather(a, b)] == ["NPU", "NPU"]
            assert barrier.calls == 2
            if mode == "standard":
                assert not hasattr(e, "mcp_windows")
            else:
                [row] = mcp_embeddings.report(
                    e,
                    [
                        {
                            "id": "demo",
                            "allowed": True,
                            "providers": ["codex"],
                            "stage": "DISCOVERY",
                            "archived": 0,
                        }
                    ],
                )["projects"]
                assert row["misses_120"] == int(same)


@host
@run
async def test_join_still_counts_against_limit_and_timeouts(e):
    await init(e)
    barrier = Barrier()

    async def guard():
        pass

    async def sub():
        return await memory.leased_embed(
            e,
            [{"task": "query", "text": "test"}],
            priority=0,
            guard=guard,
            join_key=b"x" * 32,
            before_send=lambda: None,
            tally={},
        )

    with patch.object(memory, "embed", new=barrier):
        jobs = [asyncio.create_task(sub()) for _ in range(semantic_queue.LIMIT)]
        await barrier.started.wait()
        with pytest.raises(lab_workloads.Busy):
            await sub()
        jobs.pop().cancel()
        await waiters(e, semantic_queue.LIMIT - 1)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sub(), 0.02)
        barrier.finish.set()
        await asyncio.gather(*jobs)
        assert not e.semantic_queue and barrier.calls == 1


def test_key_partition_interval_and_privacy(e):
    e.cfg.mcp_embedding_policy = "measure"
    args = [
        "demo",
        "codex",
        True,
        "grant",
        "base",
        1,
        [{"text": "private query", "task": "query"}],
        "measure",
    ]
    stamp = mcp_embeddings.key(e, *args)
    assert len(stamp) == 32
    for i, other in enumerate(
        [
            "other",
            "kimi",
            False,
            "pin",
            "revision",
            2,
            [{"text": "other", "task": "query"}],
            "share",
        ]
    ):
        copied = args[:]
        copied[i] = other
        assert stamp != mcp_embeddings.key(e, *copied)
    for tick in (0, 10, 40, 160, 760, 1361):
        mcp_embeddings.observe(e, "demo", "measure", stamp, tick, tick == 10)
    r = [
        {
            "id": "demo",
            "allowed": True,
            "providers": ["codex"],
            "stage": "DISCOVERY",
            "archived": False,
        }
    ]
    data = mcp_embeddings.report(e, r)
    assert data["projects"] == [
        {
            "project": "demo",
            "probes": 6,
            "hits": 1,
            "intervals": [1, 1, 1, 1],
            "misses_120": 2,
        }
    ]
    assert stamp.hex() not in json.dumps(data) and "private query" not in repr(
        e.mcp_windows
    )
    assert not mcp_embeddings.report(
        e,
        [
            {
                "id": "demo",
                "allowed": True,
                "providers": ["codex"],
                "stage": "DISCOVERY",
                "archived": True,
            }
        ],
    )["projects"]
    for i in range(600):
        mcp_embeddings.observe(e, "demo", "measure", i.to_bytes(32), 1400, False)
    assert len(e.mcp_windows["demo"][1]) == 256
    assert mcp_embeddings.report(e, r)["projects"][0]["probes"] == 512


@host
@run
async def test_other_hot_key_does_not_replace_subscription_identity(e):
    await init(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=fake),
    ):
        assert (await lookup(e, "add first unrelated request"))["mode"] == "NPU"
        assert (await lookup(e, "add different cold request"))["mode"] == "NPU"
    barrier = Barrier()
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=barrier),
    ):
        a = asyncio.create_task(lookup(e))
        await barrier.started.wait()
        b = asyncio.create_task(lookup(e))
        await waiters(e, 2)
        barrier.finish.set()
        assert sorted(r["mode"] for r in await asyncio.gather(a, b)) == [
            "NPU",
            "SHARED",
        ]
        assert (await lookup(e, "add first unrelated request"))["mode"] == "CACHE"
        assert barrier.calls == 1 and len(e.rag_pairs) == 3
    [window] = mcp_embeddings.report(
        e,
        [
            {
                "id": "demo",
                "allowed": True,
                "providers": ["codex"],
                "stage": "DISCOVERY",
                "archived": False,
            }
        ],
    )["projects"]
    assert window["intervals"] == [2, 0, 0, 0] and window["misses_120"] == 1


@host
@run
async def test_ipc_disconnect_releases_only_last_reader(e):
    await init(e)
    sock = e.root / "local.sock"
    barrier = Barrier()
    with (
        patch.object(Path, "cwd", return_value=e.cwd),
        patch.object(ipc, "address", return_value=sock),
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=barrier),
    ):
        async with await ipc.listen(e, sock, reload=False):
            args = {"query": "add", "action": "context", "semantic": True, "limit": 5}
            a = asyncio.create_task(ipc.call("memory_search", args))
            await barrier.started.wait()
            b = asyncio.create_task(ipc.call("memory_search", args))
            await waiters(e, 2)
            a.cancel()
            await asyncio.gather(a, return_exceptions=True)
            await waiters(e, 1)
            assert lab_workloads.occupied(e, "NPU") and not barrier.stopped.is_set()
            b.cancel()
            await asyncio.gather(b, return_exceptions=True)
            await asyncio.wait_for(barrier.stopped.wait(), 2)
            await waiters(e, 0)
            assert not lab_workloads.occupied(e, "NPU") and not e.rag_pairs


@host
@run
async def test_queued_dispatch_honors_reloaded_policy(e):
    await init(e)
    for option in ("disabled", "standard"):
        e.cfg.mcp_embedding_policy = "share"
        e.cfg.agent_rag = True
        barrier = Barrier()
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", new=barrier),
        ):
            a = asyncio.create_task(lookup(e))
            await barrier.started.wait()
            b = asyncio.create_task(lookup(e, "add distinct"))
            await waiters(e, 2)
            if option == "disabled":
                e.cfg.agent_rag = False
            else:
                e.cfg.mcp_embedding_policy = "standard"
            barrier.finish.set()
            result = await asyncio.gather(a, b, return_exceptions=True)
            if option == "disabled":
                assert all(isinstance(v, ValueError) for v in result)
            else:
                assert all(v["mode"] == "OFFLINE" for v in result)
            assert barrier.calls == 1 and not e.rag_pairs


@host
@run
async def test_two_roots_same_input_no_cross_project_flight(e):
    from worker.engine import client_dir

    from .test_system import fixture

    await init(e)
    dst = e.cwd.parent / "second"
    dst.mkdir()
    other = fixture(dst)
    setup(other)
    e.cfg.allowed_projects["other"] = other.cfg.allowed_projects["demo"]
    e.register(other.cwd, "other")
    await other.close()
    other.db.close()
    marker = client_dir.set(other.cwd)
    try:
        await atlas.refresh(e, "other")
    finally:
        client_dir.reset(marker)
    barrier = Barrier()
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=barrier),
    ):
        a = asyncio.create_task(lookup(e))
        await barrier.started.wait()
        marker = client_dir.set(other.cwd)
        try:
            b = asyncio.create_task(
                briefing.lookup(e, "other", "add", "context", True, 5)
            )
        finally:
            client_dir.reset(marker)
        await waiters(e, 2)
        assert len(e.semantic_queue) == 2
        barrier.finish.set()
        x, y = await asyncio.gather(a, b)
        assert (x["project"], y["project"]) == ("demo", "other")
        assert x["mode"] == y["mode"] == "NPU" and barrier.calls == 2
        assert len(e.rag_pairs) == 2
        allowed = {
            "id": "demo",
            "archived": False,
            "allowed": True,
            "providers": ["codex"],
            "stage": "DISCOVERY",
        }
        for changed in (
            {"archived": True},
            {"providers": ["kimi"]},
            {"allowed": False},
            {"stage": "PAUSED"},
        ):
            assert not mcp_embeddings.report(e, [allowed | changed])["projects"]
        [window] = mcp_embeddings.report(e, [allowed])["projects"]
        assert window["probes"] == 1 and window["project"] == "demo"


@host
@run
async def test_shared_queue_must_not_publish_invalid_vectors(e):
    await init(e)

    async def broken(rows):
        return [b"invalid"] * len(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=broken),
    ):
        assert (await lookup(e))["mode"] == "OFFLINE"
        assert not e.rag_pairs


@host
@run
async def test_gate_at_send_after_lease_acquired(e):
    await init(e)

    async def changed(rows):
        check = lab_workloads.DEVICE.get()["before_send"]
        check()
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        check()
        raise AssertionError("grant not rechecked before delivery")

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=changed),
    ):
        with pytest.raises(ValueError):
            await lookup(e)
        assert not e.rag_pairs
        assert atlas.idle(e)


def test_real_device_evidence_uses_same_corpus_and_no_request_fields():
    folder = Path(__file__).resolve().parents[1] / "docs/examples"
    evidence = json.loads((folder / "mcp-sharing-npu.json").read_text())
    reference = json.loads((folder / "mcp-cache-npu.json").read_text())
    assert all(
        evidence[k] == reference[k]
        for k in ("corpus", "revision", "version", "space", "index", "epoch", "model")
    )
    assert evidence["status"] == "verified" and evidence["queue"] == "native"
    assert evidence["schema"] == 2 and evidence["concurrency"] == 2
    assert len(evidence["pairs"]) == 3 and not evidence["capacity_changed"]
    assert (
        evidence["client_peak_bytes"] + evidence["npu_peak_bytes"]
        == evidence["peak_bound_bytes"]
        <= 2_000_000_000
    )
    for i, pair in enumerate(evidence["pairs"]):
        assert list(pair) == (
            ["measure", "share"] if i % 2 == 0 else ["share", "measure"]
        )
        for mode, row in pair.items():
            assert set(row) == {"npu_packets", "modes", "full_ms", "cache_ms", "busy"}
            assert row["npu_packets"] == (2 if mode == "measure" else 1)
            assert row["modes"] == ["NPU", "NPU" if mode == "measure" else "SHARED"]
            assert (
                len(row["full_ms"]) == 2
                and min(row["full_ms"]) > 0
                and row["cache_ms"] > 0
            )

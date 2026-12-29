"""Authenticated block reads must reconstruct exactly the complete dashboard."""

import asyncio
import json
import threading
from unittest.mock import patch

from worker import center, monitor_history, semantic_preflight

from .monitor_workers_pilot import Panel
from .test_monitor_history import entry, paired, put
from .test_monitor_load import card, read
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def check(panel):
    response = await panel.fetch()
    assert (
        response.headers["cache-control"] == "no-store"
        and b"private-test-data" not in response.content
    )
    body = panel.decode(response)
    assert "tasks" not in body and 0 <= len(body["worker_blocks"]) <= 64
    full = (await panel.client.get("/api/monitor")).json()
    assert panel.workers + body["cards"] == full["tasks"]
    return [part["count"] for part in body["worker_blocks"] if "tasks" in part]


def replace(e, job):
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(job), job["task_id"]))


@run
async def test_two_panels_replacements_removals_and_stale_clients(e):
    put(e, *(entry(e, i) for i in range(96)))
    app = center.app_for(e)
    async with paired(e, app, "control") as admin, paired(e, app, "read") as viewer:
        a, b = Panel(admin, True), Panel(viewer, True)
        assert await check(a) == [32] * 3
        b.version = a.version
        assert await check(b) == [32] * 3
        assert not a.groups.keys() & b.groups.keys()
        assert await check(a) == []
        with e.transaction():
            for n in (33, 42):
                e.save(entry(e, n, task="updated"))
        # The newest two rows moved out of the middle group.
        assert await check(a) == [2, 30]
        assert [x["task_id"] for x in a.workers[:2]] == [f"{i:032x}" for i in (42, 33)]
        replace(e, entry(e, 3, summary="changed without a new timestamp"))
        assert await check(a) == [32]
        # Panel B skipped the previous state. No daemon-side cursor is needed.
        assert await check(b) == [2, 30, 32]
        assert a.workers == b.workers
        e.db.execute(
            "UPDATE jobs SET body=json_set(body,'$.cleaned',1) WHERE rowid <= 32"
        )
        assert await check(a) == []
        assert len(a.workers) == 64
        e.db.execute("DELETE FROM jobs")
        assert await check(b) == [] and not b.workers and b.version == "b1"


@run
async def test_related_reads_recheck_other_blocks_and_grants(e):
    common = {
        "profile": {"version": 1},
        "history_binding": "pin",
        "history_policy": "policy",
    }
    prior = entry(e, 1, **common)
    item = entry(e, 66, **common)
    hint = {"task_id": prior["task_id"], "classification": "RELATED_TASK"}
    semantic_preflight.attach(item, [hint], {prior["task_id"]: prior})
    put(e, prior, *(entry(e, i) for i in range(2, 66)), item)
    grants = {"demo": ((1, str(e.cwd), "pin", "policy"), ["codex", "kimi"])}
    async with paired(e, center.app_for(e), "read") as client:
        panel = Panel(client, True)
        with patch.object(semantic_preflight, "permissions", return_value=grants):
            assert await check(panel) == [2, 32, 32]
            assert panel.workers[0]["related_reads"] == [hint]
            # This field affects compatibility but isn't part of the task stamp.
            revoked = prior | {"history_binding": "other"}
            assert semantic_preflight.stamp(prior) == semantic_preflight.stamp(revoked)
            replace(e, revoked)
            assert await check(panel) == [2, 32]
            assert panel.workers[0]["related_reads"] == []
            replace(e, prior)
            assert await check(panel) == [2, 32]
        with patch.object(semantic_preflight, "permissions", side_effect=[grants, {}]):
            response = await client.get(
                "/api/monitor", headers={"X-Worker-Snapshot": panel.version}
            )
            assert (
                response.status_code == 409 and b"worker_blocks" not in response.content
            )
        with patch.object(semantic_preflight, "permissions", return_value={}):
            assert (
                await check(panel) == [2, 32, 32]
                and panel.workers[0]["related_reads"] == []
            )
            e.cfg.allowed_projects["demo"].test = []
            assert await check(panel) == [2, 32, 32]


@run
async def test_planning_links_and_receipts_revalidated(e):
    prior = entry(e, 1, cleaned=True, retry_id=f"{2:032x}")
    current = entry(e, 2)
    parent = entry(e, 3)
    put(e, prior, current, parent, *(entry(e, i) for i in range(4, 65)))
    card(e, "parent", parent["task_id"])
    card(e, "child", prior["task_id"])
    async with paired(e, center.app_for(e), "control") as client:
        panel = Panel(client, True)
        assert await check(panel) == [32, 31]
        card(e, "child", prior["task_id"], parent_id="parent")
        assert await check(panel) == [31]
        assert panel.workers[-1]["planning_parent"] == "parent"
        assert panel.workers[-1]["parent_id"] == parent["task_id"]
        replace(e, current | {"cleaned": True})
        assert await check(panel) == [30]
        fresh = (await panel.fetch()).json()
        assert fresh["cards"][0]["source"] == "receipt"
        assert all("tasks" not in part for part in fresh["worker_blocks"])


@run
async def test_bounded_sparse_ranges_and_bad_headers(e):
    put(e, *(entry(e, i) for i in range(100)))
    e.db.execute("UPDATE jobs SET rowid=rowid * 10000")
    async with paired(e, center.app_for(e), "read") as client:
        panel = Panel(client, True)
        assert sum(await check(panel)) == 100
        assert len(panel.version) <= 2 + 64 * 33
        assert await check(panel) == []
        for version in ("b1,", "b1,abc", "b1" + ("," + "a" * 32) * 65):
            assert monitor_history.requested_blocks(version) is None
            body = await read(client, version)
            assert body["tasks"] == panel.workers and "worker_blocks" not in body


def test_boundary_preserves_unaffected_ranges_and_sparse_order():
    def groups(ids):
        ranges = monitor_history.worker_ranges(
            {i: i for i in ids}, [{"task_id": i} for i in ids]
        )
        assert len(ranges) <= 64
        assert [x["task_id"] for part in ranges for x in part] == ids
        return [[x["task_id"] for x in part] for part in ranges]

    before = groups(list(range(2048, 0, -1)))
    after = groups(list(range(2049, 0, -1)))
    assert after[1:-1] == before[:-2] and len(after[-1]) == 64
    groups([2**62] + [10**9 * i for i in range(500, -500, -1)] + [-(2**62)])


@run
async def test_two_panels_at_block_boundary(e):
    with patch.object(monitor_history, "MIN_WIDTH", 2):
        put(e, *(entry(e, i) for i in range(128)))
        app = center.app_for(e)
        async with paired(e, app, "control") as admin, paired(e, app, "read") as viewer:
            panels = [Panel(client, True) for client in (admin, viewer)]
            for panel in panels:
                assert await check(panel) == [2] * 64
            put(e, entry(e, 128))
            for panel in panels:
                assert await check(panel) == [1, 4]
                assert await check(panel) == []


@run
async def test_batch_during_assembly_never_mixes_revisions_and_recovers_lost_reply(e):
    put(e, *(entry(e, i) for i in range(96)))
    started, release = threading.Event(), threading.Event()
    real = monitor_history.grouped_workers

    def pause(*args):
        started.set()
        assert release.wait(5)
        return real(*args)

    async with paired(e, center.app_for(e), "read") as client:
        panel = Panel(client, True)
        await check(panel)
        initial = panel.version
        with patch.object(monitor_history, "grouped_workers", pause):
            request = asyncio.create_task(panel.fetch())
            try:
                assert await asyncio.to_thread(started.wait, 3)
                with e.transaction():
                    e.save(entry(e, 42, task="first change"))
                    e.save(entry(e, 76, task="second change"))
                    e.emit("BATCH_FINISHED", project="demo")
            finally:
                release.set()
            before = panel.decode(await request)
        assert not any(x["event_type"] == "BATCH_FINISHED" for x in before["events"])
        assert panel.version == initial and all(
            "tasks" not in p for p in before["worker_blocks"]
        )
        # Deliberately lose the first post-commit response and change another row.
        lost = await panel.fetch()
        assert lost.json()["events"][0]["event_type"] == "BATCH_FINISHED"
        e.save(entry(e, 30, task="third change"))
        await check(panel)
        assert [x["title"] for x in panel.workers[:3]] == [
            "third change",
            "second change",
            "first change",
        ]

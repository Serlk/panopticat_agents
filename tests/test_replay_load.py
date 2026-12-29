"""Dense and sparse history, cancellation and authorization on a disposable WAL."""

import asyncio
import json
import sqlite3
import threading
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

from worker import center, lab_artifacts, lab_replay
from worker import experience as ex

from .replay_load_pilot import populate
from .test_monitor_history import paired
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@run
async def test_dense_pages_only_hydrate_visible_checks(e):
    links = populate(e, 161, 24)
    cursor = {}
    seen = []
    original = lab_replay.scoped_tasks
    loaded = []

    def track(*args):
        found = original(*args)
        loaded.extend(key for key, t in found.items() if "outputs_v1" in t)
        return found

    with patch.object(lab_replay, "scoped_tasks", track):
        for size in (40, 40, 40, 40, 1):
            loaded.clear()
            result = await ex.async_snapshot(e, "demo", before=29, replay=cursor)
            rows = result["timeline"]
            assert len(loaded) == len(rows) == size
            for r in rows:
                assert r["output"]["event"] == r["id"]
                assert r["output"]["ref"] == links[r["id"]]
                seen.append(r["id"])
            if size == 40:
                cursor = lab_replay.resume(result["next_cursor"], None)
                assert cursor["last"] == [19, 1, seen[-1]]
            else:
                assert not result["more"]
    assert seen == sorted(links, reverse=True)


@run
async def test_summary_does_not_hide_receipt_in_next_sparse_window(e):
    links = populate(e, 1, 24)
    t = e.get(f"{1:032x}")
    e.emit("UNSUPPORTED_EVENT", t, at=20)
    first = e.emit("TASK_COMPLETED", t, at=21)
    result = await ex.async_snapshot(e, "demo", before=29, limit=2, replay={})
    summary, check = result["timeline"]
    assert summary["id"] == first and "output" not in summary
    assert check["output"]["ref"] == links[check["id"]]


@asynccontextmanager
async def hold_reader(e, request, original=lab_replay.page, *, lab_only=False):
    started, release = threading.Event(), threading.Event()

    def slow(source, *args):
        if lab_only and args[1].get("replay") is None:
            return original(source, *args)
        assert source.db.in_transaction and source.db is not e.db
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            source.db.execute("UPDATE jobs SET body=body")
        started.set()
        assert release.wait(5)
        return original(source, *args)

    with patch.object(lab_replay, "page", slow):
        pending = asyncio.create_task(request)
        try:
            assert await asyncio.to_thread(started.wait, 3)
            yield pending
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)


@run
async def test_concurrent_cleanup_revokes_action_without_moving_event_cut(e):
    links = populate(e, 1, 0)
    async with hold_reader(
        e, ex.async_snapshot(e, "demo", before=29, replay={})
    ) as pending:
        t = e.get(f"{1:032x}")
        with e.transaction():
            t["cleaned"] = True
            e.db.execute("UPDATE jobs SET body=?", (json.dumps(t),))
            event = e.emit("TASK_COMPLETED", t, at=22)
    result = pending.result()
    (check,) = result["timeline"]
    assert check["id"] in links and check["output"] == {"status": "CLEANED"}
    again = await ex.async_snapshot(e, "demo", before=29, replay={})
    completed, check = again["timeline"]
    assert completed["id"] == event and check["output"] == {"status": "CLEANED"}


@run
async def test_policy_modified_during_projection_fails_closed(e):
    populate(e, 1, 0)
    async with hold_reader(e, ex.async_snapshot(e, "demo")) as task:
        e.cfg.allowed_projects["demo"].exclude.append("app.py")
    with pytest.raises(ValueError, match="policy changed"):
        task.result()


@run
async def test_report_grant_revoked_during_projection(e):
    populate(e, 1, 0)
    ns, _ = lab_artifacts.history_binding(e, "demo")
    with (
        patch.object(
            lab_artifacts, "history_binding", side_effect=[(ns, "old"), (ns, "new")]
        ),
        pytest.raises(ValueError, match="history scope changed"),
    ):
        await ex.async_snapshot(e, "demo", replay={})


@run
async def test_logout_while_history_is_read(e):
    populate(e, 1, 0)
    async with paired(e, center.app_for(e), "control") as c:
        async with hold_reader(e, c.get("/api/lab/demo/experience")) as response:
            assert (await c.get("/health")).status_code == 200
            assert (
                await c.post("/api/control", json={"action": "logout"})
            ).status_code == 200
        assert (
            response.result().status_code == 401
            and b"timeline" not in response.result().content
        )


@run
async def test_cancellation_keeps_reader_slot_until_worker_stops(e):
    populate(e, 1, 0)
    async with hold_reader(e, ex.async_snapshot(e, "demo", replay={})) as task:
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and e.experience_readers == 1
        async with hold_reader(e, ex.async_snapshot(e, "demo", replay={})) as second:
            with pytest.raises(ValueError, match="history busy"):
                await ex.async_snapshot(e, "demo", replay={})
            second.cancel()
    assert task.cancelled() and second.cancelled() and e.experience_readers == 0
    assert (await ex.async_snapshot(e, "demo", replay={}))["timeline"]


@run
async def test_changed_ledger_before_dispatch_or_during_read(e):
    populate(e, 1, 0)
    with pytest.raises(ValueError, match="database changed"):
        ex._read_page(e.cfg, (0, 0), "demo", {}, {})
    async with hold_reader(e, ex.async_snapshot(e, "demo", replay={})) as response:
        e.cfg.workspace_root = str(e.root.parent / "other")
    with pytest.raises(ValueError, match="state changed"):
        response.result()


@run
async def test_busy_lab_does_not_deny_semantic_task_search(e):
    from worker import local_order

    from .test_experience import persist, synthetic_analysis
    from .test_memory import setup

    setup(e)
    t = synthetic_analysis(e, task="inspect fault")
    persist(e, t)
    async with paired(e, center.app_for(e), "control") as client:
        async with (
            hold_reader(e, client.get("/api/lab/demo/experience"), lab_only=True) as a,
            hold_reader(e, client.get("/api/lab/demo/experience"), lab_only=True) as b,
        ):
            with patch.object(local_order, "present", return_value=False):
                result = await client.post(
                    "/api/semantic/demo",
                    json={"action": "tasks", "query": "inspect fault"},
                )
            assert result.status_code == 200 and result.json()["recommendations"]
            assert e.experience_readers == 2
        assert a.result().status_code == b.result().status_code == 200


@run
async def test_busy_replay_allows_retrying_same_cursor(e):
    links = populate(e, 41, 0)
    url = "/api/lab/demo/experience"
    async with paired(e, center.app_for(e), "control") as client:
        first = await client.get(url, params={"before": 29})
        params = {"cursor": first.json()["next_cursor"]}
        async with (
            hold_reader(e, client.get(url), lab_only=True) as a,
            hold_reader(e, client.get(url), lab_only=True) as b,
        ):
            busy = await client.get(url, params=params)
            assert busy.status_code == 429
            assert busy.headers["Retry-After"] == "1"
            assert e.experience_readers == 2
        assert a.result().status_code == b.result().status_code == 200
        retried = await client.get(url, params=params)
        assert retried.status_code == 200
        assert [row["id"] for row in retried.json()["timeline"]] == [min(links)]
        assert e.experience_readers == 0

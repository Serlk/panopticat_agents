"""Authenticated in-process API, disposable WAL database. Never contact providers."""

import asyncio
import json
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

from worker import (
    board,
    center,
    profile_api,
    rag_advisor,
    semantic_preflight,
    supervision,
    usage,
)
from worker import monitor_history as mh

from .test_lab_metrics import put, task
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@asynccontextmanager
async def paired(e, app, role):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=center.ORIGIN,
        headers={"Origin": center.ORIGIN},
    ) as client:
        code = (await client.post("/api/session", json={})).json()["code"]
        e.pair({"code": code, "role": role})
        if role == "control":
            client.headers["x-csrf"] = (
                await client.post("/api/session", json={})
            ).json()["csrf"]
        yield client


def entry(e, n, **extras):
    return task(
        e,
        n,
        **(
            {
                "updated": 25,
                "model": "fixture",
                "task": "safe",
                "summary": "fixture",
                "input_bytes": 100,
                "output_bytes": 5,
                "depends_on": [],
                "provider": "codex",
                "criteria": ["private-test-data"],
            }
            | extras
        ),
    )


@run
async def test_consistent_snapshot_one_scan_preserves_existing_projections(e):
    newest = entry(e, 3, created=time.time(), rag_sample="fixture", status="COMPLETED")
    first = entry(e, 1, cleaned=True, retry_id=f"{2:032x}")
    last = entry(e, 2, cleaned=True, status="CANCELLED")
    put(e, first, last, newest)
    card = {
        "source": "plan",
        "created": 1,
        "updated": 50,
        "title": "fixture",
        "history": [],
        "task_id": "card-1",
    }
    e.db.execute(
        "INSERT INTO cards VALUES(?,?,?,1,?)",
        ("card-1", "demo", json.dumps(card), first["task_id"]),
    )
    e.emit(
        "LAB_EXAMPLE",
        project="demo",
        payload={"replay": {"revision": "private-test-data"}},
    )
    expected = {
        "tasks": board.project_tasks(
            e, semantic_preflight.project_views(e, center.view)
        ),
        "model_usage": usage.breakdown(e),
        "worker_comparison": usage.comparison(e.all()),
        "rag_usage": usage.rag_report(e, e.all()),
        "rag_advisor": rag_advisor.dashboard(e),
        "supervision": supervision.status(e),
        "codex_usage": usage.codex_usage(e),
        "strata": center.strata_status(e),
    }
    app = center.app_for(e)
    sql = []
    original = sqlite3.connect

    def track(*args, **kwargs):
        db = original(*args, **kwargs)
        db.set_trace_callback(sql.append)
        return db

    async with paired(e, app, "control") as c, paired(e, app, "read") as read:
        with (
            patch.object(mh.sqlite3, "connect", track),
            patch.object(e, "all", side_effect=AssertionError),
            patch.object(e, "get", side_effect=AssertionError),
        ):
            response = await c.get("/api/monitor")
        assert (
            response.status_code == 200
            and response.headers["cache-control"] == "no-store"
        )
        assert b"private-test-data" not in response.content
        body = response.json()
        assert {k: body[k] for k in expected} == expected
        assert body["tasks"][-1]["source"] == "receipt"
        assert body["tasks"][-1]["task_id"] == last["task_id"]
        assert body["events"][0]["event_type"] == "LAB_EXAMPLE"
        assert [s for s in sql if "FROM jobs" in s] == [
            "SELECT id,project,body FROM jobs ORDER BY rowid DESC"
        ]
        assert "PRAGMA query_only=ON" in sql
        data = (await read.get("/api/monitor")).json()
        assert "rag_advisor" not in data and all(
            not row["event_type"].startswith("LAB_") for row in data["events"]
        )
        assert (
            await read.post("/api/control", json={"action": "paused", "value": True})
        ).status_code == 403


@run
async def test_slow_reader_allows_writes_and_refreshes_next_request(e):
    reference = entry(e, 1)
    put(e, reference)
    app = center.app_for(e)
    started = threading.Event()
    release = threading.Event()
    original = usage.breakdown

    def slow(source, **options):
        assert source.db.in_transaction and source.db is not e.db
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            source.db.execute("UPDATE jobs SET body=body")
        started.set()
        assert release.wait(5)
        return original(source, **options)

    async with paired(e, app, "control") as client:
        with patch.object(usage, "breakdown", slow):
            request = asyncio.create_task(client.get("/api/monitor"))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                assert (await client.get("/health")).status_code == 200
                with e.transaction():
                    e.db.execute(
                        "UPDATE jobs SET body=?",
                        (json.dumps(reference | {"task": "new title"}),),
                    )
                    e.emit("TASK_UPDATED", project="demo")
            finally:
                release.set()
            before = (await request).json()
        after = (await client.get("/api/monitor")).json()
    assert before["tasks"][0]["title"] == "safe" and not any(
        r["event_type"] == "TASK_UPDATED" for r in before["events"]
    )
    assert after["tasks"][0]["title"] == "new title"
    assert after["events"][0]["event_type"] == "TASK_UPDATED"


@run
async def test_concurrent_roles_share_git_refresh_but_not_responses(e):
    put(e, entry(e, 1))
    e.emit("LAB_EXAMPLE", project="demo")
    app = center.app_for(e)
    started = threading.Event()
    release = threading.Event()
    original = center.projects

    def slow(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    async with paired(e, app, "control") as client, paired(e, app, "read") as reader:
        with patch.object(center, "projects", side_effect=slow) as calls:
            first = asyncio.create_task(client.get("/api/monitor"))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                second = asyncio.create_task(reader.get("/api/monitor"))
                await asyncio.sleep(0.02)
            finally:
                release.set()
            control, read = await asyncio.gather(first, second)
            assert calls.call_count == 1
            assert "rag_advisor" in control.json() and "rag_advisor" not in read.json()
            assert b"LAB_EXAMPLE" not in read.content
            e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
            changed = await reader.get("/api/monitor")
            assert calls.call_count == 2 and changed.json()["projects"][0]["archived"]


@run
async def test_logout_while_building_rejects_late_answer(e):
    put(e, entry(e, 1))
    app = center.app_for(e)
    started = threading.Event()
    release = threading.Event()
    original = mh.render

    def slow(*args):
        result = original(*args)
        started.set()
        assert release.wait(5)
        return result

    async with paired(e, app, "control") as c:
        with patch.object(mh, "render", slow):
            request = asyncio.create_task(c.get("/api/monitor"))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                assert (
                    await c.post("/api/control", json={"action": "logout"})
                ).status_code == 200
            finally:
                release.set()
            result = await request
            assert result.status_code == 401 and b"tasks" not in result.content


@run
async def test_cancel_keeps_bound_until_thread_stops(e):
    gate = mh.Refresh(e.root)
    started = threading.Event()
    release = threading.Event()

    def work():
        started.set()
        assert release.wait(5)

    async def request():
        async with gate.admit():
            await mh.offload(work)

    first = asyncio.create_task(request())
    try:
        assert await asyncio.to_thread(started.wait, 3)
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        with (
            patch.object(mh, "MAX_REQUESTS", 1),
            pytest.raises(HTTPException) as caught,
        ):
            await request()
        assert caught.value.status_code == 429 and gate.lock.locked()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert gate.pending == 0 and not gate.lock.locked()


def test_detail_scopes_jobs_in_sql(e):
    put(e, entry(e, 1), entry(e, 2), entry(e, 3, project="other"))
    e.db.execute("UPDATE jobs SET body='invalid' WHERE project='other'")
    rows = e.all(project="demo")
    assert [r["task_id"] for r in rows] == [f"{i:032x}" for i in [2, 1]]
    assert profile_api.detail(e, "demo")["modules"]
    plan = e.db.execute(
        "EXPLAIN QUERY PLAN SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC",
        ("demo",),
    ).fetchall()
    assert any("jobs_by_project" in row[3] for row in plan)


@run
async def test_profile_only_change_during_read_rejects_stale_access(e):
    from worker import profiles

    put(e, entry(e, 1))
    version, profile = profiles.stored(e, "demo")
    profile.priority = 2
    version = profiles.change(e, "demo", profiles.dump(profile), version, commit=True)[
        "version"
    ]
    assert version == 1 and profile.kimi_enabled
    registry = tuple(e.db.execute("SELECT * FROM registry").fetchone())
    app = center.app_for(e)
    entered = threading.Event()
    release = threading.Event()
    original = mh.render

    def slow(*args):
        result = original(*args)
        entered.set()
        assert release.wait(5)
        return result

    async with paired(e, app, "control") as c:
        with patch.object(mh, "render", slow):
            request = asyncio.create_task(c.get("/api/monitor"))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                profile.kimi_enabled = False
                profiles.change(e, "demo", profiles.dump(profile), version, commit=True)
                assert (
                    tuple(e.db.execute("SELECT * FROM registry").fetchone()) == registry
                )
            finally:
                release.set()
            result = await request
        assert result.status_code == 409 and b"tasks" not in result.content
        current = (await c.get("/api/monitor")).json()["projects"][0]
        assert current["profile_version"] == 2 and not current["kimi_enabled"]

"""Static publication and project isolation under shared scheduling. Local fixtures only."""

import asyncio
import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import inspection, routing
from worker.engine import Engine

from . import test_static_read as reads
from .project_concurrency_pilot import history
from .test_lease_contention import writer
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


def receipts(e):
    return [v for v in e.events() if v["event_type"] == "TOOL_COMPLETED"]


@run
async def test_one_live_check_per_page_inside_writer(e):
    reads.setup(e)
    observed = []
    original = routing.changed

    def observe(*args, **kwargs):
        observed.append(e.db.in_transaction)
        return original(*args, **kwargs)

    async def work(*args):
        with patch.object(routing, "changed", observe):
            return await reads.inspect(*args)

    configure(e, Fake("codex", work))
    t = await reads.delegate(e)
    assert t["status"] == "COMPLETED"
    assert observed == [True] * 4
    assert len(receipts(e)) == 4


@run
async def test_waiting_read_never_materializes_after_exclusion(e):
    reads.setup(e)
    denied = []

    async def work(cfg, folder, prompt, sid, execute):
        with writer(e) as peer, patch.object(inspection.Reader, "_read") as read:
            peer.execute("BEGIN IMMEDIATE")
            page = asyncio.create_task(execute({"tool": "read_file", "path": "app.py"}))
            await asyncio.sleep(0)
            assert not page.done() and not read.called
            e.cfg.allowed_projects["demo"].exclude.append("app.py")
            peer.commit()
            with pytest.raises(ValueError):
                await page
            read.assert_not_called()
            denied.append(True)
            e.cfg.allowed_projects["demo"].exclude.pop()
        return None, {"summary": "inspected"}, 8

    configure(e, Fake("codex", work))
    t = await reads.delegate(e)
    assert denied == [True] and not receipts(e)
    assert t["status"] != "COMPLETED"
    assert not t["attempts"][0]["inspection"]["files_read"]


@run
async def test_commit_failure_rolls_back_pages_and_skill_but_charges_budget(e):
    reads.setup(e)
    readers = []
    read = inspection.Reader._read

    def capture(reader, obj):
        readers.append(reader)
        return read(reader, obj)

    async def work(cfg, folder, prompt, sid, execute):
        e.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TEMP TABLE parent(n INTEGER PRIMARY KEY);
            CREATE TEMP TABLE child(n INTEGER REFERENCES parent(n) DEFERRABLE INITIALLY DEFERRED);
            CREATE TEMP TRIGGER fail_commit AFTER INSERT ON jobs
            BEGIN INSERT INTO child VALUES(42); END;
        """)
        with patch.object(inspection.Reader, "_read", capture):
            for req in (
                {"tool": "read_skill", "name": "verify"},
                {"tool": "read_file", "path": "app.py"},
            ):
                with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
                    await execute(req)
                assert not e.db.in_transaction and not receipts(e)
        e.db.execute("DROP TRIGGER fail_commit")
        r = readers[0]
        assert r.calls == 2 and not r.pages["app.py"]
        assert not r.record["skills_read"] and not r.record["files_read"]
        return await reads.inspect(cfg, folder, prompt, sid, execute)

    configure(e, Fake("codex", work))
    t = await reads.delegate(e)
    assert t["status"] == "COMPLETED"
    assert readers[0] is readers[1] and readers[0].calls == 6
    assert len(receipts(e)) == 4


def test_active_index_preserves_required_history_and_global_capacity(e):
    configure(e, Fake("codex"))
    e.providers.save("provider/codex", enabled=True, limit=1)
    history(e, 1000)
    with patch.object(e, "start"):
        first = e.submit(job(kind="analyze", provider="codex"))["task_id"]
        second = e.submit(job(kind="analyze", provider="codex", priority=2))["task_id"]
    task = e.get(second)
    task["depends_on"] = [first]
    e.save(task)
    prerequisite = e.get(first)
    assert routing.ready(e)[0] == first
    for kind, status, ready in (
        ("analyze", "COMPLETED", True),
        ("task", "COMPLETED", False),
        ("task", "REVIEW_PENDING", False),
        ("task", "APPROVED", False),
        ("task", "APPLIED", True),
        ("analyze", "FAILED", False),
    ):
        prerequisite.update(kind=kind, status=status)
        e.save(prerequisite)
        assert {t["task_id"] for t in e.scheduling_jobs()} == {first, second}
        choice = routing.ready(e)
        assert (choice[0] if choice else None) == (second if ready else None)
    task["depends_on"] = ["f" * 32]
    e.save(task)
    assert routing.ready(e) is None
    task["depends_on"] = []
    e.save(task)
    assert e.provider_jobs("demo") == e.all(project="demo")
    assert e.providers.choose(task)[0] == "codex"
    foreign = e.get("0" * 32)
    foreign["status"] = "RUNNING"
    e.save(foreign)
    assert e.providers.choose(task) == (None, "capacity")
    assert e.provider_jobs("demo") == [foreign] + e.all(project="demo")
    assert len(e.scheduling_jobs()) == 2
    foreign["status"] = "COMPLETED"
    e.save(foreign)
    assert e.providers.choose(task)[0] == "codex"
    assert e.scheduling_jobs() == [task]


def test_upgrade_without_index_or_with_invalid_history(e):
    history(e, 1)
    e.db.execute("DROP INDEX jobs_active")
    assert not e.scheduling_jobs()
    e.db.execute("UPDATE jobs SET body='invalid'")
    upgraded = Engine(e.cfg, e.cwd)
    try:
        assert upgraded.db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='jobs_active'"
        ).fetchone()
        with pytest.raises(json.JSONDecodeError):
            upgraded.scheduling_jobs()
        with pytest.raises(json.JSONDecodeError):
            upgraded.provider_jobs("demo")
    finally:
        upgraded.db.close()


def test_only_project_edits_look_for_implicit_dependencies(e):
    history(e, 8)
    with patch.object(e, "start"), patch.object(e, "local", wraps=e.local) as local:
        first = e.submit(job(paths=["app.py"]))["task_id"]
        other = e.submit(job(paths=["test_app.py"]))["task_id"]
        same = e.submit(job(paths=["app.py"]))["task_id"]
        assert not e.get(other)["depends_on"] and e.get(same)["depends_on"] == [first]
        assert local.call_count == 3
        assert all(c.kwargs == {"project": "demo"} for c in local.call_args_list)
        local.reset_mock()
        read = e.submit(job(kind="analyze", paths=["app.py"], depends_on=[other]))
        assert e.get(read["task_id"])["depends_on"] == [other]
        local.assert_not_called()


@run
async def test_cancelled_page_charged_once_without_coverage(e):
    reads.setup(e)
    readers = []
    reserve = inspection.Reader.pending

    def capture(reader, obj):
        readers.append(reader)
        return reserve(reader, obj)

    async def work(cfg, folder, prompt, sid, execute):
        with writer(e) as peer, patch.object(inspection.Reader, "pending", capture):
            peer.execute("BEGIN IMMEDIATE")
            page = asyncio.create_task(
                execute({"tool": "read_skill", "name": "verify"})
            )
            await asyncio.sleep(0)
            assert readers and not page.done()
            page.cancel()
            with pytest.raises(asyncio.CancelledError):
                await page
            peer.rollback()
        r = readers[0]
        assert r.calls == 1 and not r.record["skills_read"] and not receipts(e)
        return await reads.inspect(cfg, folder, prompt, sid, execute)

    configure(e, Fake("codex", work))
    t = await reads.delegate(e)
    assert t["status"] == "COMPLETED" and readers[0].calls == 5
    assert len(receipts(e)) == 4

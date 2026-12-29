"""Crash at the Git/SQLite boundary in disposable repositories only."""

import asyncio
import sqlite3
import subprocess
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from worker import routing, runtime, trees
from worker.engine import Engine
from worker.server import TaskView

from .test_sqlite_full import events, full
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, job, pages, submit

pytestmark = host


async def approved(e):
    with patch.object(runtime, "invoke", fix):
        task = await submit(e)
        key, rev = task["task_id"], task["result_revision"]
        assert (await e.test(key))["exit"] == 0
        pages(e, key)
        e.approve(key, rev, "Review of addition in isolated checkout")
        return key, rev


async def applied(e):
    key, rev = await approved(e)
    return key, rev, e.apply(key, rev)["commit"]


def crash(e, key, rev, when, *, rollback=True):
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import os, sys
from pathlib import Path
from worker import trees
from worker.engine import Engine
from worker.policy import ROOT,load

root,state,key,rev,when,direction=sys.argv[1:]
cfg = load(ROOT / "config.example.toml")
cfg.workspace_root=state
cfg.allowed_projects["demo"].path=root
engine=Engine(cfg,Path(root),existing=True)
git=trees.git
def interrupted(root, *args, **kwargs):
    if args[0]=="merge":
        if when=="after":
            git(root,*args,**kwargs)
        os._exit(74)
    return git(root,*args,**kwargs)
trees.git=interrupted
engine.apply(key,rev,rollback=direction=="undo")
""",
            str(e.cwd),
            str(e.root),
            key,
            rev,
            when,
            "undo" if rollback else "apply",
        ],
        timeout=20,
        check=False,
    )
    assert proc.returncode == 74


def recover(e):
    peer = Engine(e.cfg, e.cwd, existing=True)
    peer.daemon = True
    try:
        git = trees.git

        def read(root, *args, **kwargs):
            assert args[0] not in {
                "merge",
                "commit-tree",
                "read-tree",
                "update-index",
                "reset",
                "checkout",
            }
            return git(root, *args, **kwargs)

        with (
            patch.object(trees, "git", read),
            patch.object(trees, "integrate", side_effect=AssertionError),
        ):
            asyncio.run(peer.recover())
            asyncio.run(peer.recover())
    finally:
        peer.db.close()


def assert_reverted(e, key, rev, applied_oid, reverted):
    row = e.get(key)
    assert row["status"] == "APPLIED" and row["commit"] == applied_oid
    assert row["rollback"] == reverted and not row.get("pending_rollback")
    assert TaskView(**e.report(row)).rollback == reverted
    with patch.object(trees, "integrate", side_effect=AssertionError):
        assert e.apply(key, rev, rollback=True)["rollback"] == reverted
        with pytest.raises(ValueError):
            e.apply(key, rev)
        with pytest.raises(ValueError):
            e.apply(key, "0" * 64, rollback=True)
    assert trees.head(e.cwd) == reverted
    assert (
        events(e, key, "INTEGRATION_STARTED")
        == events(e, key, "INTEGRATION_COMPLETED")
        == 1
    )
    assert (
        events(e, key, "INTEGRATION_ROLLED_BACK")
        == events(e, key, "ROLLBACK_STARTED")
        == 1
    )
    assert (e.cwd / "app.py").read_text().endswith("a-b\n")


def test_process_exits_after_git_before_sqlite(e):
    key, rev, oid = asyncio.run(applied(e))
    crash(e, key, rev, "after")
    reverted = trees.head(e.cwd)
    assert reverted != oid
    pending = e.get(key)
    assert pending["status"] == "APPLYING"
    assert TaskView(**e.report(pending)).pending_rollback == reverted
    for rollback in (False, True):
        with pytest.raises(ValueError):
            e.apply(key, rev, rollback=rollback)
    with e.lock("repo-demo"):
        recover(e)
        assert e.get(key)["status"] == "APPLYING"
    recover(e)
    assert_reverted(e, key, rev, oid, reverted)


@pytest.mark.parametrize(
    "change", ["before", "dirty", "branch", "parent", "snapshot", "moved", "untracked"]
)
def test_uncertain_rollback_never_replays_or_certifies(e, change):
    key, rev, oid = asyncio.run(applied(e))
    crash(e, key, rev, "before" if change == "before" else "after")
    current = trees.head(e.cwd)
    assert (current == oid) == (change == "before")
    if change == "dirty":
        (e.cwd / "test_app.py").write_text("private change")
    elif change == "branch":
        trees.git(e.cwd, "branch", "another")
        trees.git(e.cwd, "symbolic-ref", "HEAD", "refs/heads/another")
    elif change == "parent":
        row = e.get(key)
        row["commit"] = row["base_revision"]
        row["pending_commit"] = row["commit"]
        e.save(row)
    elif change == "snapshot":
        (e.folder(key) / (rev + ".json")).write_text("{}")
    elif change == "moved":
        tree = trees.git(e.cwd, "rev-parse", "HEAD^{tree}").decode().strip()
        other = (
            trees.git(
                e.cwd,
                "commit-tree",
                tree,
                "-p",
                current,
                "-m",
                "another",
                env={
                    "GIT_AUTHOR_NAME": "Fixture",
                    "GIT_AUTHOR_EMAIL": "test@localhost",
                },
            )
            .decode()
            .strip()
        )
        trees.git(e.cwd, "update-ref", "HEAD", other, current)
    elif change == "untracked":
        (e.cwd / "untracked").write_text("private")
    before = {p.name: p.read_bytes() for p in e.cwd.iterdir() if p.is_file()}
    head = trees.head(e.cwd)
    recover(e)
    failed = e.get(key)
    assert (
        failed["status"] == "FAILED" and failed["reason"] == "verify_checkout_manually"
    )
    assert not failed.get("approval") and not failed.get("rollback")
    assert not events(e, key, "INTEGRATION_ROLLED_BACK")
    assert trees.head(e.cwd) == head
    assert before == {p.name: p.read_bytes() for p in e.cwd.iterdir() if p.is_file()}


@pytest.mark.parametrize("stage", ["intent", "result"])
def test_full_at_rollback_boundary(e, stage):
    key, rev, oid = asyncio.run(applied(e))
    field = "pending_rollback" if stage == "intent" else "rollback"
    with full(e, f"json_extract(NEW.body,'$.{field}') IS NOT NULL"):
        with pytest.raises(sqlite3.Error) as fault:
            e.apply(key, rev, rollback=True)
        assert fault.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    assert not events(e, key, "INTEGRATION_ROLLED_BACK")
    if stage == "intent":
        assert trees.head(e.cwd) == oid and e.get(key)["status"] == "APPLIED"
        assert not events(e, key, "ROLLBACK_STARTED")
        e.apply(key, rev, rollback=True)
    else:
        assert e.get(key)["status"] == "APPLYING" and trees.head(e.cwd) != oid
        recover(e)
    assert_reverted(e, key, rev, oid, trees.head(e.cwd))


def test_rollback_preflight_and_enclosing_transaction(e):
    key, rev, oid = asyncio.run(applied(e))
    before = e.get(key)
    with e.transaction(), pytest.raises(ValueError):
        e.apply(key, rev, rollback=True)
    assert trees.head(e.cwd) == oid
    (e.cwd / "local").write_text("untracked")
    with pytest.raises(ValueError, match="dirty"):
        e.apply(key, rev, rollback=True)
    assert e.get(key) == before and not events(e, key, "ROLLBACK_STARTED")
    assert trees.head(e.cwd) == oid


def test_reverted_dependency_fails_even_with_a_pinned_base(e):
    key, rev, _oid = asyncio.run(applied(e))
    with patch.object(e, "start"):
        child = e.submit(job(kind="analyze", depends_on=[key]))["task_id"]
    row = e.get(child)
    row["base_hash"] = "a" * 64
    e.save(row)
    e.apply(key, rev, rollback=True)
    assert not routing.ready(e)
    with ExitStack() as held:
        assert e._reserve(child, held) is None
    assert e.get(child)["reason"] == "dependency"


def test_branch_switch_during_journal_write_never_updates_other_branch(e):
    key, rev, oid = asyncio.run(applied(e))
    trees.git(e.cwd, "branch", "another")
    save = e.save

    def switch(row):
        result = save(row)
        if row.get("pending_rollback") and row["status"] == "APPLYING":
            trees.git(e.cwd, "symbolic-ref", "HEAD", "refs/heads/another")
        return result

    with patch.object(e, "save", switch), pytest.raises(ValueError):
        e.apply(key, rev, rollback=True)
    assert trees.branch(e.cwd) == "refs/heads/another"
    assert trees.git(e.cwd, "rev-parse", "refs/heads/main").decode().strip() == oid
    assert trees.head(e.cwd) == oid
    assert (e.cwd / "app.py").read_text().endswith("a+b\n")
    assert not events(e, key, "INTEGRATION_ROLLED_BACK")


def test_dependent_waits_for_receipt_and_fails_after_recovery(e):
    key, rev, _ = asyncio.run(applied(e))
    with patch.object(e, "start"):
        child = e.submit(job(kind="analyze", depends_on=[key]))["task_id"]
    crash(e, key, rev, "after")
    assert not routing.ready(e)
    with ExitStack() as held, pytest.raises(ValueError, match="busy"):
        e._reserve(child, held)
    assert e.get(child)["status"] == "QUEUED"
    with patch.object(Engine, "start"):
        recover(e)
    with ExitStack() as held:
        assert e._reserve(child, held) is None
    assert e.get(child)["reason"] == "dependency"


def test_daemon_revisits_undo_after_transient_lock_and_full_database(e):
    key, rev, oid = asyncio.run(applied(e))
    crash(e, key, rev, "after")
    reverted = trees.head(e.cwd)
    e.daemon = True

    async def scenario():
        attempted = asyncio.Event()
        save = e.save

        def observe(t):
            if t.get("rollback"):
                attempted.set()
            return save(t)

        with e.lock("repo-demo"):
            await e.recover()
            assert e.get(key)["status"] == "APPLYING"
        with (
            patch.object(e, "save", observe),
            patch.object(trees, "integrate", side_effect=AssertionError),
        ):
            monitor = asyncio.create_task(e.monitor())
            try:
                with full(e, "json_extract(NEW.body,'$.rollback') IS NOT NULL"):
                    await asyncio.wait_for(attempted.wait(), 7)
                    assert e.get(key)["status"] == "APPLYING"
                    assert not events(e, key, "INTEGRATION_ROLLED_BACK")
                    attempted.clear()
                await asyncio.wait_for(attempted.wait(), 8)
                assert not monitor.done()
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)

    asyncio.run(scenario())
    assert_reverted(e, key, rev, oid, reverted)


def test_replaced_checkout_cannot_receive_rollback(e):
    key, rev, oid = asyncio.run(applied(e))
    row = e.get(key)
    row["history_binding"] = "f" * 20
    e.save(row)
    with pytest.raises(ValueError):
        e.apply(key, rev, rollback=True)
    assert trees.head(e.cwd) == oid and not events(e, key, "ROLLBACK_STARTED")


def test_recovery_rechecks_version_after_background_git_read(e):
    key, rev, _ = asyncio.run(applied(e))
    crash(e, key, rev, "after")
    verify = trees.verify_transition

    def changed(*args):
        verify(*args)
        peer = Engine(e.cfg, e.cwd, existing=True)
        try:
            newer = peer.get(key)
            newer["summary"] = "concurrent update"
            peer.save(newer)
        finally:
            peer.db.close()

    with patch.object(trees, "verify_transition", changed):
        asyncio.run(e.recover())
    row = e.get(key)
    assert row["summary"] == "concurrent update" and row["status"] == "APPLYING"
    assert not events(e, key, "INTEGRATION_ROLLED_BACK")
    recover(e)
    assert e.get(key)["summary"] == "concurrent update"
    assert events(e, key, "INTEGRATION_ROLLED_BACK") == 1


def test_pending_scan_includes_forward_and_reverse_and_pages_by_id(e):
    with patch.object(e, "start"):
        ids = [e.submit(job(kind="analyze"))["task_id"] for _ in range(13)]
    for i in ids:
        t = e.get(i)
        t["status"] = "APPLYING"
        if i not in ids[:3]:
            t["pending_rollback"] = "a" * 40
        e.save(t)
    first, after = e.pending_integration_ids("")
    second, end = e.pending_integration_ids(after)
    assert len(first) == 8 and after == first[-1] and end == ""
    assert first + second == sorted(ids)

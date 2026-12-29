"""Forward integration crash tests on real disposable Git checkouts and WAL."""

import asyncio
import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import routing, trees

from .test_rollback_recovery import approved, crash, recover
from .test_sqlite_full import events, full
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, job

pytestmark = host


def assert_applied_once(e, i, rev, parent, commit):
    assert trees.head(e.cwd) == commit
    assert trees.git(e.cwd, "rev-parse", "HEAD^").decode().strip() == parent
    t = e.get(i)
    assert t["status"] == "APPLIED" and t["commit"] == commit
    assert t["approval"] == t["reviewed"] == rev == t["tested"]
    assert t["pending_commit"] == commit and not t.get("apply_intent")
    with patch.object(trees, "integrate", side_effect=AssertionError):
        assert e.apply(i, rev)["commit"] == commit
    assert (
        events(e, i, "INTEGRATION_STARTED")
        == events(e, i, "INTEGRATION_COMPLETED")
        == 1
    )
    entry = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE task_id=? AND event_type='INTEGRATION_COMPLETED'",
        (i,),
    ).fetchone()
    replay = json.loads(entry[0])["replay"]
    assert (
        replay["digest"] == rev
        and replay["revision"] == commit
        and replay["base_revision"] == parent
    )


def test_crash_after_merge_recovers_once_and_releases_dependency(e):
    i, rev = asyncio.run(approved(e))
    base = trees.head(e.cwd)
    with patch.object(e, "start"):
        child = e.submit(job(kind="analyze", depends_on=[i]))["task_id"]
    crash(e, i, rev, "after", rollback=False)
    oid = trees.head(e.cwd)
    assert oid != base and e.get(i)["pending_commit"] == oid
    assert e.get(i)["status"] == "APPLYING" and not routing.ready(e)
    assert not events(e, i, "INTEGRATION_COMPLETED")
    with patch("worker.engine.Engine.start"):
        recover(e)
    assert_applied_once(e, i, rev, base, oid)
    assert routing.ready(e)[0] == child
    assert e.apply(i, rev, rollback=True)["rollback"] == trees.head(e.cwd)


def test_capacity_failure_before_merge_keeps_checkout_unchanged(e):
    i, rev = asyncio.run(approved(e))
    base = trees.head(e.cwd)
    with full(e, "json_extract(NEW.body,'$.pending_commit') IS NOT NULL"):
        with pytest.raises(sqlite3.OperationalError) as fault:
            e.apply(i, rev)
        assert fault.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    assert trees.head(e.cwd) == base and not e.get(i).get("pending_commit")
    assert not events(e, i, "INTEGRATION_STARTED")
    assert not events(e, i, "INTEGRATION_COMPLETED")


def test_capacity_failure_after_merge_retries_only_the_receipt(e):
    i, rev = asyncio.run(approved(e))
    parent = trees.head(e.cwd)
    with full(e, "json_extract(NEW.body,'$.status')='APPLIED'"):
        with pytest.raises(sqlite3.OperationalError) as fault:
            e.apply(i, rev)
        assert fault.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    oid = trees.head(e.cwd)
    assert oid != parent and not events(e, i, "INTEGRATION_COMPLETED")
    with full(e, "json_extract(NEW.body,'$.status')='APPLIED'"):
        asyncio.run(e.recover())
        assert e.get(i)["status"] == "APPLYING"
    recover(e)
    assert_applied_once(e, i, rev, parent, oid)


@pytest.mark.parametrize(
    "reason",
    [
        "before",
        "legacy",
        "author",
        "test",
        "receipt",
        "policy",
        "confirmation",
        "dirty",
        "event",
        "branch",
        "decision",
        "snapshot",
        "moved",
    ],
)
def test_unproven_integration_remains_manual(e, reason):
    i, rev = asyncio.run(approved(e))
    crash(e, i, rev, "before" if reason == "before" else "after", rollback=False)
    t = e.get(i)
    if reason == "legacy":
        t.pop("apply_intent", None)
    elif reason == "author":
        t["authors"].append(t["decision"]["reviewer"])
    elif reason == "test":
        t["tests"][-1]["revision"] = "f" * 64
    elif reason == "receipt":
        t["outputs_v1"]["items"]["t1"]["event_id"] += 1
    elif reason == "policy":
        t["tested_policy"] = {}
    elif reason == "confirmation":
        e.cfg.require_user_approval = True
    elif reason == "dirty":
        (e.cwd / "app.py").write_text("private change")
    elif reason == "event":
        e.db.execute(
            "DELETE FROM events WHERE task_id=? AND event_type='REVIEW_APPROVED'", (i,)
        )
    elif reason == "branch":
        trees.git(e.cwd, "branch", "another")
        trees.git(e.cwd, "symbolic-ref", "HEAD", "refs/heads/another")
    elif reason == "decision":
        del t["decision"]["result"]
    elif reason == "snapshot":
        (e.folder(i) / (rev + ".json")).write_text("{}")
    elif reason == "moved":
        tree = trees.git(e.cwd, "rev-parse", "HEAD^{tree}").decode().strip()
        other = (
            trees.git(
                e.cwd,
                "commit-tree",
                tree,
                "-p",
                t["base_revision"],
                "-m",
                "unrelated",
                env={
                    "GIT_AUTHOR_NAME": "Fixture",
                    "GIT_AUTHOR_EMAIL": "test@localhost",
                },
            )
            .decode()
            .strip()
        )
        trees.git(e.cwd, "update-ref", "HEAD", other, t["pending_commit"])
    e.save(t)
    head = trees.head(e.cwd)
    contents = (e.cwd / "app.py").read_bytes()
    recover(e)
    assert (
        e.get(i)["status"] == "FAILED"
        and e.get(i)["reason"] == "verify_checkout_manually"
    )
    assert not e.get(i).get("approval")
    assert not events(e, i, "INTEGRATION_COMPLETED")
    assert trees.head(e.cwd) == head and (e.cwd / "app.py").read_bytes() == contents
    with pytest.raises(ValueError):
        e.apply(i, rev)


@pytest.mark.parametrize(
    "change",
    [
        "binding",
        "last_test",
        "missing_test",
        "wrong_project",
        "wrong_correlation",
        "receipt",
        "reviewed",
        "author",
        "archive",
        "test_event",
        "decision",
    ],
)
def test_lost_evidence_refuses_forward_merge(e, change):
    i, rev = asyncio.run(approved(e))
    t = e.get(i)
    if change == "binding":
        t["history_binding"] = "f" * 20
    elif change == "missing_test":
        t["tests"] = []
    elif change == "wrong_project":
        e.db.execute(
            "UPDATE events SET project_id='other' WHERE event_type='REVIEW_APPROVED'"
        )
    elif change == "wrong_correlation":
        e.db.execute(
            "UPDATE events SET correlation_id='other' WHERE event_type='TEST_COMPLETED'"
        )
    elif change == "last_test":
        t["tests"][-1]["revision"] = "a" * 64
    elif change == "receipt":
        t["outputs_v1"]["items"]["t1"]["seal"] = "a" * 64
    elif change == "reviewed":
        t["reviewed"] = None
    elif change == "author":
        t["decision"]["authors"] = t["authors"] = ["codex"]
    elif change == "archive":
        e.register(e.cwd, "demo")
        e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
    elif change == "test_event":
        e.db.execute(
            "UPDATE events SET task_id='different' WHERE event_type='TEST_COMPLETED'"
        )
    elif change == "decision":
        del t["decision"]["test_at"]
    e.save(t)
    with pytest.raises(ValueError):
        e.apply(i, rev)
    assert trees.head(e.cwd) == t["base_revision"]
    assert not events(e, i, "INTEGRATION_STARTED") and not events(
        e, i, "INTEGRATION_COMPLETED"
    )


def test_confirmation_can_still_be_given_after_refused_apply(e):
    e.cfg.require_user_approval = True
    i, rev = asyncio.run(approved(e))
    with pytest.raises(ValueError, match="local user confirmation"):
        e.apply(i, rev)
    assert e.get(i)["status"] == "APPROVED"
    assert not events(e, i, "INTEGRATION_STARTED")


@pytest.mark.parametrize("after", [False, True])
def test_review_quota_does_not_invalidate_historical_merge(e, after):
    i, rev = asyncio.run(approved(e))
    base = trees.head(e.cwd)
    if after:
        crash(e, i, rev, "after", rollback=False)
    e.providers.save("pool/codex", state="OPEN", reason="quota", next=0)
    with pytest.raises(ValueError):
        e.providers.check_reviewer(e.get(i), "codex")
    if after:
        oid = trees.head(e.cwd)
        recover(e)
        assert_applied_once(e, i, rev, base, oid)
        assert e.providers.read("pool/codex")["state"] == "OPEN"
    else:
        with pytest.raises(ValueError):
            e.apply(i, rev)
        assert trees.head(e.cwd) == base and not events(e, i, "INTEGRATION_STARTED")


@pytest.mark.parametrize("when", ["before", "after"])
def test_collision_does_not_publish_or_replay(e, when):
    i, rev = asyncio.run(approved(e))
    if when == "after":
        crash(e, i, rev, "after", rollback=False)
    index = len(e.get(i)["history"]) + int(when == "before")
    key = f"{i}:{index}"
    e.emit("UNRELATED", project="elsewhere", key=key)
    head = trees.head(e.cwd)
    if when == "before":
        with pytest.raises(ValueError):
            e.apply(i, rev)
    recover(e)
    assert not events(e, i, "INTEGRATION_COMPLETED")
    assert e.get(i)["status"] == ("FAILED" if when == "after" else "REVIEW_PENDING")
    if when == "after":
        assert events(e, i, "TASK_FAILED") == 1
    assert trees.head(e.cwd) == head
    assert (
        e.db.execute("SELECT event_type FROM events WHERE dedupe=?", (key,)).fetchone()[
            0
        ]
        == "UNRELATED"
    )


@pytest.mark.parametrize("change", ["revoke", "branch", "dirty", "after_merge"])
def test_gate_rechecked_after_git_returns(e, change):
    from worker.engine import Engine

    i, rev = asyncio.run(approved(e))
    call = "integrate" if change == "after_merge" else "verify_transition"
    original = getattr(trees, call)

    def raced(*args):
        result = original(*args)
        if change == "branch":
            trees.git(e.cwd, "branch", "another")
            trees.git(e.cwd, "symbolic-ref", "HEAD", "refs/heads/another")
        elif change == "dirty":
            (e.cwd / "app.py").write_text("another change")
        else:
            peer = Engine(e.cfg, e.cwd, existing=True)
            try:
                peer.providers.save("provider/codex", enabled=False)
            finally:
                peer.db.close()
        return result

    if change == "after_merge":
        with patch.object(trees, call, raced), pytest.raises(ValueError):
            e.apply(i, rev)
        recover(e)
    else:
        crash(e, i, rev, "after", rollback=False)
        with patch.object(trees, call, raced):
            recover(e)
    t = e.get(i)
    assert t["status"] == "FAILED" and t["reason"] == "verify_checkout_manually"
    assert trees.head(e.cwd) == t["pending_commit"] and not events(
        e, i, "INTEGRATION_COMPLETED"
    )


@pytest.mark.parametrize("change", ["grant", "root", "project"])
def test_live_watcher_handles_invalid_binding_after_busy_startup(e, change):
    i, rev = asyncio.run(approved(e))
    crash(e, i, rev, "after", rollback=False)
    e.daemon = True

    async def scenario():
        with e.lock(i):
            await e.recover()
            assert e.get(i)["status"] == "APPLYING"
            if change == "grant":
                del e.cfg.allowed_projects["demo"]
            else:
                e.db.execute(
                    "UPDATE jobs SET body=json_remove(body, ?) WHERE id=?",
                    ("$." + change, i),
                )
        with patch.object(trees, "verify_transition", side_effect=AssertionError):
            e.event.clear()
            watcher = asyncio.create_task(e._watch_integrations())
            try:
                await asyncio.wait_for(e.event.wait(), 2)
                assert not watcher.done()
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    asyncio.run(scenario())
    assert e.get(i)["status"] == "FAILED" and not events(e, i, "INTEGRATION_COMPLETED")

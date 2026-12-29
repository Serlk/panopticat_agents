"""Synthetic assignments only, through the real ledger and API boundaries."""

import asyncio
import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import center, delivery, lab_metrics, provider_api, providers, server, usage
from worker.engine import Engine, compact

from .test_monitor_history import paired
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


@run
async def test_loss_then_cancel_cannot_be_replayed_by_ui_or_mcp(e):
    e.register(e.cwd, "demo")
    a, b = Fake("kimi", "network"), Fake("codex")
    configure(e, a, b)
    task = await submit(e, provider="kimi", kind="research")
    key = task["task_id"]
    assert task["status"] == providers.WAIT and task["reason"] == "network"
    assert not b.calls and len(a.calls) == 1
    # The pool can recover independently, but this request has no receipt.
    e.db.execute("UPDATE breaker SET state='CLOSED',reason='',next=0")
    m = server.build(e)
    for name in ("kimi_status", "agent_providers"):
        report = (await m.call_tool(name, {"task_id": key}))[1]
        assert report["replay_blocked"] and report["delivery"] == "UNKNOWN"
    assert "delivery" not in json.dumps(providers.checkpoint(task))
    report = (await m.call_tool("kimi_stats", {}))[1]
    assert report["delivery_counts"] == {"UNKNOWN": 1} and report["replay_blocked"] == 1
    async with paired(e, center.app_for(e), "control") as c:
        data = (await c.get("/api/providers")).json()
        assert data["jobs"][0]["replay_blocked"]
        assert data["jobs"][0]["attempts"][0]["delivery"] == "UNKNOWN"
        assert data["providers"][0]["delivery_counts"] == {"UNKNOWN": 1}
        assert (
            await c.post("/api/control", json={"action": "cancel", "id": key})
        ).status_code == 200
        assert (
            await c.post("/api/control", json={"action": "retry", "id": key})
        ).status_code == 409
    again = Engine(e.cfg, e.cwd)
    try:
        configure(again, a, b)
        await again.recover()
        again.providers.tick()
        async with paired(again, center.app_for(again), "control") as c:
            monitor = (await c.get("/api/monitor")).json()
            row = next(t for t in monitor["tasks"] if t["task_id"] == key)
            assert row["status"] == "CANCELLED" and row["replay_blocked"]
            assert row["attempts"][0]["delivery"] == "UNKNOWN"
            assert (
                await c.post("/api/control", json={"action": "retry", "id": key})
            ).status_code == 409
        assert len(again.all()) == 1 and not again.live
        assert len(a.calls) == 1 and not b.calls
    finally:
        await again.close()
        again.db.close()


@run
async def test_receipt_without_edits_and_retry_are_atomic(e):
    a = Fake("kimi")
    configure(e, a)
    task = await submit(e, provider="kimi")
    key = task["task_id"]
    assert task["status"] == "FAILED" and compact(task)["delivery"] == "RECEIVED"
    action = center.Action(action="retry", id=key)
    with (
        patch.object(e.providers, "stopped", return_value=False),
        pytest.raises(ValueError),
    ):
        center.perform(e, action)
    before_dirs = {p for p in e.root.iterdir() if p.is_dir()}
    e.db.execute("""CREATE TEMP TRIGGER fail_second BEFORE INSERT ON jobs
                    WHEN json_extract(NEW.body,'$.status')='QUEUED'
                    BEGIN SELECT RAISE(ABORT,'no space'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        center.perform(e, action)
    assert not e.task(key).get("retry_id") and len(e.all()) == 1
    assert len(a.calls) == 1 and not e.live
    e.db.execute("DROP TRIGGER fail_second")
    assert before_dirs == {p for p in e.root.iterdir() if p.is_dir()}

    # Fail at COMMIT, after both the retry link and the new job were written.
    e.db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TEMP TABLE valid(n INTEGER PRIMARY KEY);
        CREATE TEMP TABLE child(n INTEGER REFERENCES valid(n) DEFERRABLE INITIALLY DEFERRED);
        CREATE TEMP TRIGGER fail_commit AFTER INSERT ON jobs
        WHEN json_extract(NEW.body,'$.status')='QUEUED'
        BEGIN INSERT INTO child VALUES(42); END;
    """)
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        center.perform(e, action)
    assert (
        not e.db.in_transaction
        and len(e.all()) == 1
        and not e.task(key).get("retry_id")
    )
    assert len(a.calls) == 1 and not e.live
    assert before_dirs == {p for p in e.root.iterdir() if p.is_dir()}
    e.db.execute("DROP TRIGGER fail_commit")
    center.perform(e, action)
    retry = e.task(key)["retry_id"]
    await e.live[retry]
    with pytest.raises(ValueError):
        center.perform(e, action)
    assert len(e.all()) == 2 and len(a.calls) == 2


@pytest.mark.parametrize("kind", ["cancel", "exception", "peer_quota"])
def test_ambiguous_interruption_is_not_a_refusal(e, kind):
    async def interrupt(*args):
        if kind == "exception":
            raise ValueError("private diagnostic")
        if kind == "peer_quota":
            e.signal(e.all()[0]["task_id"], "quota")
        raise asyncio.CancelledError

    agent = Fake("kimi", interrupt)
    configure(e, agent)
    t = asyncio.run(submit(e, provider="kimi", kind="research"))
    if kind == "peer_quota":
        assert t["reason"] == "quota" and compact(t)["delivery"] == "UNKNOWN"
        e.cancel(t["task_id"])
    else:
        assert compact(t)["delivery"] == "MAY_HAVE_SENT"
    assert compact(t)["replay_blocked"]
    with pytest.raises(ValueError):
        center.perform(e, center.Action(action="retry", id=t["task_id"]))
    assert len(agent.calls) == 1 and len(e.all()) == 1


def test_old_and_invalid_receipts():
    assert delivery.status({"reason": "uncertain"}) == {
        "delivery": None,
        "replay_blocked": True,
    }
    assert delivery.status({"attempts": [{}]}) == {
        "delivery": "UNRECORDED",
        "replay_blocked": False,
    }
    assert not delivery.ambiguous(
        {"status": "RUNNING", "attempts": [{"delivery": "MAY_HAVE_SENT"}]}
    )
    for value in ("private diagnostic", {}, None):
        row = {"provider": "demo", "delivery": value, "nested": "private"}
        assert delivery.history(row) == {"provider": "demo", "delivery": "UNKNOWN"}
        assert delivery.ambiguous({"attempts": [row]})
    assert not delivery.ambiguous({"attempts": [{"delivery": "REFUSED"}]})


@run
async def test_outcomes_are_scoped_and_do_not_create_usage(e):
    e.register(e.cwd, "demo")
    configure(e, Fake("kimi", "quota"), Fake("codex"))
    t = await submit(e, provider="kimi", kind="research")
    assert [delivery.mark(a) for a in t["attempts"]] == ["REFUSED", "RETURNED"]
    assert not compact(t)["replay_blocked"]
    other = t | {"task_id": "f" * 32, "project": "foreign"}
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        (other["task_id"], "foreign", json.dumps(other)),
    )
    expected = {"kimi": {"REFUSED": 1}, "codex": {"RETURNED": 1}}
    snapshot = provider_api.snapshot(e, "demo")
    assert {p["id"]: p["delivery_counts"] for p in snapshot["providers"]} == expected
    for rows in (
        lab_metrics.cohorts(e, "demo"),
        [r for r in usage.breakdown(e) if r["project_id"] == "demo"],
    ):
        assert {r["provider"]: r["delivery_counts"] for r in rows} == expected
        assert all(
            r["attempts"] == 1
            and not r.get("requests")
            and not r.get("known_tokens")
            and not r.get("measured")
            for r in rows
        )
    t["attempts"][0].update(
        delivery="untrusted content", transport_error="private error"
    )
    e.save(t)
    assert "untrusted content" not in json.dumps(center.view(t))
    assert "private error" not in json.dumps(provider_api.snapshot(e, "demo"))


@run
async def test_live_dispatch_is_distinct_from_unknown_after_cancellation(e):
    from .test_system import job

    started, finish = asyncio.Event(), asyncio.Event()

    async def pause(*args):
        started.set()
        await finish.wait()
        raise asyncio.CancelledError

    agent = Fake("kimi", pause)
    configure(e, agent)
    key = e.submit(job(provider="kimi", kind="research"))["task_id"]
    future = e.live[key]
    await started.wait()
    try:
        current = compact(e.task(key))
        assert current["status"] == "RUNNING" and current["delivery"] == "MAY_HAVE_SENT"
        assert not current["replay_blocked"]
        assert provider_api.snapshot(e)["providers"][0]["delivery_counts"] == {
            "MAY_HAVE_SENT": 1
        }
        assert usage.breakdown(e)[0]["requests"] is None
    finally:
        finish.set()
        await future
    assert compact(e.task(key))["replay_blocked"]


def test_strata_waiting_excludes_replay_blocks():
    from worker.monitor_history import strata_counts

    waiting = {"provider": "strata", "status": providers.WAIT}
    assert strata_counts(
        [
            waiting,
            waiting | {"reason": "uncertain"},
            waiting | {"attempts": [{"delivery": "UNKNOWN"}], "reason": "quota"},
        ]
    ) == (0, 1)

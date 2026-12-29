"""Delivery observations in the scoped history, using disposable adapters only."""

import asyncio
import json
import sqlite3

import pytest

from worker import center, delivery, lab_replay, trees
from worker import experience as ex
from worker.store import move

from .snapshot_contention import probe
from .test_experience import persist, synthetic_analysis
from .test_lab_replay import lab, view
from .test_monitor_history import paired
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run, submit


def history(e, token=None):
    cursor = lab_replay.resume(token, None)
    state = ex.request(e, "demo", cursor.get("before"), 80)
    state["replay"] = cursor
    return lab_replay.page(e, "demo", state, ex.read_git(state, "demo"))["timeline"]


def marks(rows):
    return [row["delivery"] for row in reversed(rows) if "delivery" in row]


@run
async def test_handoff_history_retains_each_owner_and_old_delivery(e):
    e.register(e.cwd, "demo")
    configure(e, Fake("kimi", "quota"), Fake("codex"))
    t = await submit(e, provider="kimi", kind="research")
    rows = history(e)
    assert marks(rows) == [
        "PREPARED",
        "MAY_HAVE_SENT",
        "REFUSED",
        "PREPARED",
        "MAY_HAVE_SENT",
        "RECEIVED",
        "RETURNED",
    ]
    steps = [x for x in reversed(rows) if "delivery" in x]
    assert [(x["provider"], x["attempt"]) for x in steps] == [("kimi", 1)] * 3 + [
        ("codex", 2)
    ] * 4
    assert steps[-2]["assigned_at"] <= steps[-2]["reply_at"] <= steps[-2]["at"]
    assert steps[-2]["event"] == "LAB_ADAPTER_REPLY"
    complete = next(x for x in rows if x["event"] == "TASK_COMPLETED")
    assert marks(history(e, complete["event_cursor"]))[-1] == "RETURNED"
    assert not any("replay" in x["sanitized_payload"] for x in e.events())
    assert not marks(ex.snapshot(e, "demo")["timeline"])
    t["attempts"][-1]["delivery"] = "ERROR"
    persist(e, t)
    assert marks(history(e)) == marks(rows)
    async with paired(e, center.app_for(e), "control") as c:
        url = "/api/lab/demo/experience"
        page = (await c.get(url, params={"cursor": steps[-2]["event_cursor"]})).json()
        assert marks(page["timeline"]) == marks(rows)[:-1]
        assert page["timeline"][0]["id"] == steps[-2]["id"]
        assert (
            await c.get(url, params={"cursor": steps[-2]["event_cursor"] + "x"})
        ).status_code == 409
    e.cfg.allowed_projects["demo"].exclude.append("app.py")
    assert not marks(history(e))
    with pytest.raises(ValueError, match="scope"):
        history(e, steps[-2]["event_cursor"])


@run
async def test_open_request_and_later_reply_do_not_rewrite_checkpoint(e):
    e.register(e.cwd, "demo")
    started, release = asyncio.Event(), asyncio.Event()

    async def stalled(*args):
        started.set()
        await release.wait()
        return "session", {"summary": "done"}, 1

    configure(e, Fake("kimi", stalled))
    key = e.submit(job(provider="kimi"))["task_id"]
    future = e.live[key]
    await started.wait()
    try:
        frozen = history(e)
        assert marks(frozen) == ["PREPARED", "MAY_HAVE_SENT"]
    finally:
        release.set()
        await future
    assert e.get(key)["status"] == "FAILED"
    assert marks(history(e)) == marks(frozen) + ["RECEIVED", "RECEIVED"]
    e.save(e.get(key))
    assert marks(history(e, frozen[0]["event_cursor"])) == marks(frozen)
    assert marks(history(e)).count("RECEIVED") == 2


@run
async def test_restart_after_reply_before_publication(e):
    e.register(e.cwd, "demo")
    result = await probe(e, "restart")
    assert result["requeued"] == 0
    rows = history(e)
    assert marks(rows) == ["PREPARED", "MAY_HAVE_SENT", "RECEIVED", "UNKNOWN"]
    unknown = next(x for x in rows if x.get("delivery") == "UNKNOWN")
    assert unknown["replay_blocked"]
    assert not any(x["event"] == "REVIEW_REQUESTED" for x in rows)


def bound(e):
    e.register(e.cwd, "demo")
    return synthetic_analysis(
        e,
        created=1,
        history=[],
        history_binding=ex.identity(e.cwd),
        history_policy=trees.digest(sorted(e.cfg.allowed_projects["demo"].exclude)),
        attempts=[{"at": 2, "provider": "kimi", "delivery": "MAY_HAVE_SENT"}],
        status="RUNNING",
    )


def test_atomic_recovery_failure_and_cancellation(e):
    t = bound(e)
    persist(e, t)
    e.db.execute("""CREATE TEMP TRIGGER fail_job BEFORE INSERT ON jobs
                    BEGIN SELECT RAISE(ABORT,'no space'); END""")
    move(t, "CANCELLED")
    with pytest.raises(sqlite3.IntegrityError):
        e.save(t)
    assert not e.db.in_transaction and not marks(history(e))
    assert e.get(t["task_id"])["status"] == "RUNNING"
    e.db.execute("DROP TRIGGER fail_job")
    e.save(t)
    e.save(t)
    rows = history(e)
    assert marks(rows) == ["MAY_HAVE_SENT"]
    cancel = next(x for x in rows if x["event"] == "TASK_CANCELLED")
    step = next(x for x in history(e, cancel["event_cursor"]) if x.get("delivery"))
    assert (
        step["replay_blocked"]
        and step["at"] == cancel["at"]
        and step["id"] < cancel["id"]
    )


def test_reject_unbound_and_malformed_evidence_and_keep_legacy(e):
    t = bound(e)
    persist(e, t)
    valid = delivery.evidence(t, "RECEIVED") | {"reply_at": 4}
    for change in (
        {"schema": True},
        {"attempt": True},
        {"attempt": 2},
        {"provider": "codex"},
        {"binding": "wrong"},
        {"policy": "wrong"},
        {"reply_at": 6},
        {"reply_at": 1},
        {"assigned_at": 3},
        {"delivery": "RETURNED"},
    ):
        e.emit("LAB_ADAPTER_REPLY", t, at=5, payload={"replay": valid | change})
    e.emit("LAB_ADAPTER_REPLY", t, at=5, source="client", payload={"replay": valid})
    e.emit("PROVIDER_ASSIGNED", t, at=2, payload={"provider": "kimi", "attempt": 1})
    rows = view(e, 10, limit=40)["timeline"]
    assert [r["event"] for r in rows] == ["PROVIDER_ASSIGNED"]
    assert "delivery" not in rows[0]


def test_event_selection_freezes_ties_and_both_logs(e):
    t = bound(e)
    persist(e, t)
    lab(e, 5, "old")
    lab(e, 6, "chosen")
    e.emit(
        "HEAD_CHANGED",
        project="demo",
        source="git",
        at=6,
        payload={"observation": True, "repository_id": "a" * 24, "head": "b" * 40},
    )
    e.emit(
        "LAB_ADAPTER_REPLY",
        t,
        at=6,
        payload={"replay": delivery.evidence(t, "RECEIVED") | {"reply_at": 5}},
    )
    e.emit(
        "LAB_PROVIDER_DELIVERY",
        t,
        at=6,
        payload={
            "replay": delivery.evidence(t, "RETURNED") | {"replay_blocked": False}
        },
    )
    rows = view(e, 10, limit=10)["timeline"]
    saved, reply, git, chosen, old = rows
    assert saved["delivery"] == "RETURNED"
    lab(e, 4, "late")
    e.emit("TASK_COMPLETED", t, at=5)
    page = view(e, token=reply["event_cursor"], limit=20)
    assert [x["id"] for x in page["timeline"]] == [
        x["id"] for x in (reply, git, chosen, old)
    ]
    assert page["observed_head"]["at"] == 6
    page = view(e, token=chosen["event_cursor"])
    assert page["observed_head"] is None and page["timeline"][0]["id"] == chosen["id"]
    page = view(e, token=page["next_cursor"])
    assert page["observed_head"] is None and page["timeline"][0]["id"] == old["id"]
    assert "late" not in json.dumps(page)


def test_selection_keeps_prior_stamps_written_later_in_the_same_snapshot(e):
    t = bound(e)
    persist(e, t)
    e.emit(
        "LAB_PROVIDER_DELIVERY",
        t,
        at=6,
        payload={
            "replay": delivery.evidence(t, "RETURNED") | {"replay_blocked": False}
        },
    )
    e.emit("TASK_COMPLETED", t, at=5)
    for stamp in (6, 4):
        e.emit(
            "HEAD_CHANGED",
            project="demo",
            source="git",
            at=stamp,
            payload={
                "observation": True,
                "repository_id": "a" * 24,
                "head": str(stamp) * 40,
            },
        )
    initial = view(e, 10, limit=20)["timeline"]
    saved = next(x for x in initial if x.get("delivery") == "RETURNED")
    page = view(e, token=saved["event_cursor"], limit=1)
    assert page["observed_head"] == {"at": 4, "revision": "4" * 40}
    assert [r["id"] for r in page["timeline"]] == [saved["id"]]
    older = view(e, token=page["next_cursor"], limit=20)
    assert older["observed_head"] == page["observed_head"]
    assert [r["event"] for r in older["timeline"]] == ["TASK_COMPLETED", "HEAD_CHANGED"]

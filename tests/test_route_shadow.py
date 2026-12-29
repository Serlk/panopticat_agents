"""Only isolated temporary repositories, test adapters and synthetic ratings."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import lab_registry, supervision
from worker import route_shadow as shadow

from .test_routing_history import add, sample
from .test_system import e as e  # noqa: PLC0414


def report(e):
    return shadow.report(e, "demo", lab_registry.scope(e, "demo"))


def seed(e, count, *, stale=False):
    task = sample(e)
    for i in range(count):
        fields = {
            key: task[key] for key in ("root", "history_binding", "history_policy")
        }
        if stale:
            fields["history_binding"] = "previous"
        row = add(e, i, **fields)
        add(
            e,
            i,
            **fields,
            operator_rating={"stamp": supervision.stamp(row), "value": 1},
        )
    return task


def assigned(e):
    return e.db.execute(
        "SELECT event_id,sanitized_payload FROM events WHERE event_type='PROVIDER_ASSIGNED'"
    ).fetchall()


@pytest.mark.parametrize(
    "count,actual,reason",
    [(0, "codex", "UNCHANGED"), (3, "kimi", "LOW_EVIDENCE"), (4, "kimi", "SUPPORTED")],
)
def test_probe_commit_vote_and_privacy(e, count, actual, reason):
    t = seed(e, count)
    ordinary = e.providers.choose(t)
    record = {}
    assert e.providers.choose(t, observation=record) == ordinary
    assert ordinary[0] == actual
    assert record["reason"] == reason
    assert not assigned(e)
    assert report(e)["assignments"] == 0
    with patch.object(e.providers, "choose", wraps=e.providers.choose) as choose:
        asyncio.run(e.schedule(t["task_id"]))
        assert choose.call_count == 1
    assert len(assigned(e)) == 1
    assert sum(len(a.calls) for a in e.providers.adapters.values()) == 1
    assert "route" not in json.loads(assigned(e)[0][1])
    assert json.loads(assigned(e)[0][1])["replay"]["route"] == record
    assert (
        "replay"
        not in next(v for v in e.events() if v["event_type"] == "PROVIDER_ASSIGNED")[
            "sanitized_payload"
        ]
    )
    item = report(e)
    assert item["assignments"] == 1 and item["differences"] == (count == 3)
    (group,) = item["groups"]
    assert group["judged"] == 0 and group["actual"] == actual
    assert group["total"] == count and group["good"] == count
    assert group["alternative"] == ("kimi" if count == 4 else "codex")
    done = e.get(t["task_id"])
    supervision.rate(e, done["task_id"], supervision.stamp(done), 1)
    item = report(e)
    assert item["groups"][0]["accepted"] == item["groups"][0]["judged"] == 1
    assert t["task_id"] not in json.dumps(item) and str(e.cwd) not in json.dumps(item)
    assert shadow.report(e, "demo", "old") is None


def test_probe_safety_explicit_and_abort(e):
    t = seed(e, 3)
    row = add(e, 8, owner="codex")
    add(
        e,
        8,
        owner="codex",
        **{k: t[k] for k in ("root", "history_binding", "history_policy")},
        operator_rating={"stamp": supervision.stamp(row), "value": -1},
    )
    record = {}
    actual, why = e.providers.choose(t, observation=record)
    assert record["guarded"] and record["reason"] == "AVOID_FAILURE"
    assert record["alternative"] == actual == "kimi"
    with pytest.raises(RuntimeError), e.transaction():
        e.providers.begin(t, actual, why, "fixture", observation=record)
        raise RuntimeError
    assert not assigned(e)
    e.providers.choose(e.get(t["task_id"]) | {"provider": "codex"}, observation=record)
    assert not record


def test_old_history_is_excluded_before_comparing(e):
    t = seed(e, 3, stale=True)
    record = {}
    assert e.providers.choose(t, observation=record) == e.providers.choose(t)
    assert record["total"] == 0 and record["actual"] == "codex"


def test_tampering_retry_and_retention(e):
    t = seed(e, 3)
    asyncio.run(e.schedule(t["task_id"]))
    ev, raw = assigned(e)[0]
    assert report(e)["assignments"] == 1
    for change in (
        {"version": "unknown"},
        {"actual": "codex"},
        {"total": True},
        {"reason": "SUPPORTED"},
        {"alternative": "kimi"},
        {"kind": "task"},
        {"category": "private text"},
    ):
        data = json.loads(raw)
        data["replay"]["route"].update(change)
        e.db.execute(
            "UPDATE events SET sanitized_payload=? WHERE event_id=?",
            (json.dumps(data), ev),
        )
        assert report(e)["assignments"] == 0
    e.db.execute("UPDATE events SET sanitized_payload=? WHERE event_id=?", (raw, ev))
    done = e.get(t["task_id"])
    for change in (
        {"history_policy": "other"},
        {"task_id": "other"},
        {"root": "other"},
        {"project": "other"},
        {"attempts": [dict(done["attempts"][0], assigned_model="wrong")]},
        {"attempts": [dict(done["attempts"][0], assignment_event=ev + 1)]},
    ):
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?",
            (json.dumps(done | change), t["task_id"]),
        )
        assert report(e)["assignments"] == 0
    done["attempts"].append(dict(done["attempts"][0], at=done["updated"] + 1))
    done["operator_rating"] = {"stamp": supervision.stamp(done), "value": 1}
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(done), t["task_id"]))
    assert report(e)["groups"][0]["judged"] == 0
    e.db.execute("UPDATE events SET timestamp=0 WHERE event_id=?", (ev,))
    assert not report(e)["assignments"]


def test_unbound_penalty_other_role_cannot_change_actual_or_baseline(e):
    task = seed(e, 0)
    for i in range(3):
        add(
            e,
            i,
            owner="codex",
            kind="task",
            role="developer",
            status="REJECTED",
            history_binding="previous",
        )
    record = {}
    assert e.providers.choose(task, observation=record) == e.providers.choose(task)
    assert record["baseline"] == record["actual"] == "codex"


def test_prepared_or_stale_attempt_cannot_verify_a_rating(e):
    t = seed(e, 3)
    asyncio.run(e.schedule(t["task_id"]))
    task = e.get(t["task_id"])
    task["operator_rating"] = {"stamp": supervision.stamp(task), "value": 1}
    for change in ({"delivery": "PREPARED"}, {"failed": True}, {"end": None}):
        body = task | {"attempts": [task["attempts"][0] | change]}
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(body), t["task_id"])
        )
        assert report(e)["groups"][0]["judged"] == 0


def test_projection_has_assignment_and_event_bounds(e):
    from worker import shadow_policy

    task = seed(e, 3)
    asyncio.run(e.schedule(task["task_id"]))
    ev, raw = assigned(e)[0]
    with e.transaction():
        e.emit("PROVIDER_ASSIGNED", e.get(task["task_id"]), payload=json.loads(raw))
        for _ in range(shadow.LIMIT):
            e.emit("PROVIDER_ASSIGNED", project="other")
    assert report(e)["assignments"] == 1
    with e.transaction():
        for _ in range(shadow.LIMIT):
            e.emit("PROVIDER_ASSIGNED", project="demo")
    assert report(e)["assignments"] == 0
    e.db.execute("DELETE FROM events WHERE event_id>?", (ev,))
    assert report(e)["assignments"] == 1
    with patch.object(shadow_policy, "EVENT_TAIL", 3), e.transaction():
        for _ in range(3):
            e.emit("TASK_QUEUED", project="other")
        assert report(e)["assignments"] == 0


def test_incomplete_or_large_job_is_not_exposed(e):
    task = seed(e, 3)
    asyncio.run(e.schedule(task["task_id"]))
    active = e.get(task["task_id"])
    for value in (
        active | {"summary": "a" * 65536},
        active | {"shared_scope": True, "scope_policy": "outdated"},
    ):
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(value), task["task_id"])
        )
        assert not report(e)["groups"]

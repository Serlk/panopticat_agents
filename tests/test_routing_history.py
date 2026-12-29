"""Preserve admission, ordering, provider penalties and independently verified history."""

import json
from unittest.mock import patch

import pytest

from worker import admin, profiles, routing, supervision, trees
from worker.engine import Engine

from .test_profiles import put
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import job


def add(e, i, **values):
    t = {
        "project": "demo",
        "root": str(e.cwd),
        "history_binding": admin.identity(e.cwd),
        "history_policy": trees.digest(sorted(e.cfg.allowed_projects["demo"].exclude)),
        "task_id": f"{i:032x}",
        "status": "COMPLETED",
        "owner": "kimi",
        "category": "source_analysis",
        "role": "researcher",
        "kind": "analyze",
        "updated": i,
        "attempts": [{}],
        "tests": [],
    } | values
    e.db.execute(
        "INSERT OR REPLACE INTO jobs VALUES (?,?,?)",
        (t["task_id"], t["project"], json.dumps(t)),
    )
    return t


def sample(e):
    configure(e, Fake("codex"), Fake("kimi"))
    put(e)
    e.providers.save("chains", researcher=["codex", "kimi"])
    with patch.object(e, "start"):
        return e.get(e.submit(job(kind="analyze", role="researcher"))["task_id"])


def compare(e, t):
    with patch.object(e, "provider_jobs", return_value=e.provider_jobs(t["project"])):
        old = e.providers.choose(t)
    assert e.providers.choose(t) == old
    return old


@pytest.mark.parametrize("legacy", [False, True])
def test_exact_windows_row_order_capacity_and_replacement(e, legacy):
    t = sample(e)
    p = profiles.stored(e, "demo")[1]
    if legacy:
        for index in ("jobs_recent", "jobs_by_owner", "jobs_evidence", "jobs_waiting"):
            e.db.execute("DROP INDEX " + index)
    for i in range(13):
        add(
            e, i, status="REJECTED" if i in (8, 9, 10) else "COMPLETED", updated=100 - i
        )
    add(e, 14, project="other", status="RUNNING", owner="codex")
    add(e, 15, status="RUNNING", category="testing", owner="codex")
    add(e, 16, status="WAITING_FOR_PROVIDER")
    assert [
        int(r["task_id"], 16) for r in e.routing_jobs("demo", "source_analysis")
    ] == [15, 12, 11, 10, 9, 8, 7]
    assert routing.decide(e, p, "source_analysis")["reason"] != "recent_failures"
    add(e, 1, reason="review_limit", updated=0)
    assert routing.decide(e, p, "source_analysis")["reason"] == "recent_failures"
    assert [int(r["task_id"], 16) for r in e.running_jobs()] == [15, 14]
    assert [int(r["task_id"], 16) for r in e.provider_watch()] == [16, 15, 14]
    assert [
        int(r["task_id"], 16)
        for r in e.provider_jobs(
            "demo", category="source_analysis", owners=["kimi", "codex"]
        )
    ] == [1, 16, 15, 14, 12, 11, 10, 9, 8, 7, 6, 5]
    assert compare(e, t)[0] == "kimi"
    for i in range(21, 40):
        add(e, i, owner="codex", tests=[{"exit": 1}] if i % 2 else [])
    add(e, 14, project="other")
    compare(e, t | {"provider": "codex"})


def test_adaptive_evidence_older_than_penalty_window(e):
    t = sample(e)
    for i in range(15):
        row = add(e, i, updated=100)
        add(
            e,
            i,
            updated=100,
            operator_rating={
                "stamp": supervision.stamp(row),
                "value": 1 if i >= 5 else -1,
            },
        )
    for i in range(20, 40):
        add(e, i, updated=200, operator_rating={"stamp": "wrong", "value": -1})
    for i in range(40, 100):
        add(e, i, updated=300)
    provider, reason = compare(e, t)
    assert provider == "kimi" and reason.startswith("adaptive") and "10/10" in reason
    add(
        e,
        12,
        updated=100,
        operator_rating={"stamp": supervision.stamp(e.get(f"{12:032x}")), "value": -1},
    )
    assert compare(e, t)[0] == "codex"


def test_old_cross_category_concern_keeps_exact_revision(e):
    t = sample(e)
    task = add(
        e,
        0,
        kind="task",
        phase="task",
        authors=["kimi"],
        status="REVIEW_PENDING",
        branch="main",
        result_revision="result",
        base_revision="base",
    )
    link = {
        "source": task["task_id"],
        "base": "base",
        "branch": "main",
        "digest": "result",
    }
    add(
        e, 1, owner="codex", advisory=link, category="testing", summary="ISSUES pending"
    )
    add(
        e,
        2,
        kind="task",
        phase="task",
        status="FAILED",
        authors=["kimi"],
        rollback="yes",
    )
    for i in range(3, 25):
        add(e, i)

    def score():
        selected = e.provider_jobs(
            "demo", category=t["category"], owners=["codex", "kimi"], adaptive=True
        )
        assert len(selected) < len(e.all())
        result = supervision.scores(selected)
        assert result == supervision.scores(e.all())
        return result[supervision.key(task)]

    assert score()["concern"] and score()["recent_failure"]
    add(
        e,
        1,
        owner="codex",
        advisory=link | {"digest": "old"},
        category="testing",
        summary="ISSUES pending",
    )
    assert not score()["concern"]


def test_invalid_row_cannot_vanish_during_reconciliation(e):
    e.db.execute("INSERT INTO jobs VALUES('broken','demo','invalid')")
    for _ in range(2):
        restored = Engine(e.cfg, e.cwd)
        try:
            with pytest.raises(json.JSONDecodeError):
                restored.routing_jobs("demo", "testing")
            with pytest.raises(json.JSONDecodeError):
                restored.provider_jobs("other", category="testing", owners=["kimi"])
            with pytest.raises(json.JSONDecodeError):
                restored.provider_watch()
        finally:
            restored.db.close()

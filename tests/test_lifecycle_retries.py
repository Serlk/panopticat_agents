"""A manual retry is another execution of the same objective."""

import json

import pytest

from worker import lab_lifecycle, lab_metrics

from .test_lab_metrics import RESULT, put, rag_costs, rag_sample, task, workflows
from .test_p100_costs import claim, finish, measured
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


def chain(e):
    jobs = rag_sample(e)
    parent, child = jobs[-1], jobs[3]
    parent["retry_id"] = child["task_id"]
    child["created"] = 20
    child["attempts"][0].update(at=22, end=28)
    return jobs, parent, child


@pytest.mark.parametrize("legacy", [False, True])
def test_manual_retry_counts_once_across_provider_change_and_reviews(e, legacy):
    jobs, parent, child = chain(e)
    child["attempts"][0].update(provider="kimi", model="second")
    child.update(owner="kimi", authors=["kimi"])
    child["decision"]["authors"] = ["kimi"]
    reviews = [
        task(
            e,
            n,
            kind="analyze",
            status="COMPLETED",
            advisory={"source": t["task_id"], "branch": "main", "digest": RESULT},
        )
        for n, t in [(42, parent), (44, child)]
    ]
    put(e, *reviews, *jobs)
    if legacy:
        finish(e, parent, claim(e, parent))
    else:
        measured(e, parent)
    report = rag_costs(e)
    assert report["eligible"] == 6 and report["retries"] == 1
    if legacy:
        assert not report["pairs"] and report["gaps"]["environment"] == 1
    else:
        [pair] = report["pairs"]
        assert pair["enabled"] == {"closed": 3, "accepted": 3, "with_hints": 3}
        assert [
            (p["provider"], p["disabled"], p["enabled"]) for p in pair["components"]
        ] == [("codex", 300, 400), ("kimi", 0, 60), ("p100", 0, 38)]
    [group] = workflows(e)[1]
    assert group["closed"] == group["accepted"] == group["covered"] == 6
    assert group["switched"] == group["retries"] == 1
    assert group["components"][0]["review_tokens"] == 100
    assert group["components"][-1]["tokens"] == 38
    assert group["components"][-1]["runtime_reports"] == int(not legacy)
    assert parent["task_id"] not in json.dumps(report)


def test_control_switch_does_not_create_spurious_savings(e):
    jobs, parent, _ = chain(e)
    parent["attempts"][0]["rag_assigned"] = False
    put(e, *jobs)
    report = rag_costs(e)
    assert report["pairs"] == [] and report["incomplete"] == 1
    assert report["gaps"]["invalid"] == 1
    assert workflows(e)[1][0]["covered"] == 6


def test_pending_retry_invalidates_earlier_comparison(e):
    jobs, _, child = chain(e)
    # Three other complete jobs still qualify on each side.
    extra = rag_sample(e)[3]
    extra["task_id"] = extra["decision"]["task"] = "9" * 32
    child.update(status="QUEUED", owner="unassigned", history=[], attempts=[])
    put(e, *jobs, extra)
    report = rag_costs(e)
    assert report["pairs"] == [] and report["pending_retries"] == 1
    [group] = workflows(e)[1]
    assert group["covered"] < group["closed"]


@pytest.mark.parametrize(
    "reason",
    ["base", "root", "missing", "cycle", "time", "status", "fork", "malformed"],
)
def test_corrupt_retry_cannot_produce_a_comparison(e, reason):
    jobs, parent, child = chain(e)
    if reason == "base":
        child["base_revision"] = "b" * 40
    elif reason == "root":
        parent["root"] = "other"
    elif reason == "missing":
        parent["retry_id"] = "missing"
    elif reason == "cycle":
        child["retry_id"] = parent["task_id"]
    elif reason == "time":
        child["created"] = 1
    elif reason == "status":
        parent["status"] = "RUNNING"
    elif reason == "fork":
        jobs[0]["retry_id"] = child["task_id"]
    elif reason == "malformed":
        parent["retry_id"] = ["bad"]
    put(e, *jobs)
    assert not rag_costs(e)["pairs"]
    assert workflows(e)[1][0]["covered"] < workflows(e)[1][0]["closed"]


def test_reverse_order_chain_and_repeated_report(e):
    jobs, parent, child = chain(e)
    middle = rag_sample(e)[-1]
    middle.update(task_id="f" * 32, created=19, retry_id=child["task_id"])
    parent["retry_id"] = middle["task_id"]
    put(e, *jobs, middle)
    w = lab_lifecycle.Workflows()
    lab_metrics.cohorts(e, "demo", workflows=w)
    report = w.rag_report()
    assert report == w.rag_report()
    [pair] = report["pairs"]
    assert pair["enabled"]["accepted"] == pair["enabled"]["closed"] == 3
    assert report["retries"] == 2
    assert pair["components"][0]["enabled"] == 540
    assert w.result() == w.result()


def test_unsettled_keeps_predecessor_and_linked_costs(e):
    _, parent, child = chain(e)
    child.update(status="QUEUED", owner="unassigned", attempts=[], history=[])
    review = task(
        e,
        40,
        kind="analyze",
        status="COMPLETED",
        advisory={"source": parent["task_id"], "branch": "main", "digest": RESULT},
    )
    put(e, child, review, parent)
    finish(e, parent, claim(e, parent))
    [row] = workflows(e)[1]
    assert row["unsettled"] and row["accepted"] == row["closed"] == 0
    assert [c["tokens"] for c in row["components"]] == [230, 38]


def test_fork_suffix_is_not_a_new_objective(e):
    jobs, first, child = chain(e)
    second = jobs[0]
    second.update(status="FAILED", retry_id=child["task_id"])
    fourth = jobs[1]
    fourth["created"] = 30
    child.update(status="FAILED", retry_id=fourth["task_id"])
    put(e, fourth, child, first, second)
    [row] = workflows(e)[1]
    assert row["closed"] == row["accepted"] == 0
    assert row["unsettled"] and row["components"][0]["tokens"] == 440
    assert rag_costs(e)["retry_history_incomplete"]


def test_overflow_preserves_known_spend_and_provider_results(e, monkeypatch):
    jobs, _, _ = chain(e)
    put(e, *jobs)
    monkeypatch.setattr(lab_lifecycle, "MAX_LINKS", 0)
    models, [row] = workflows(e)
    assert models and row["unsettled"] and row["components"][0]["tokens"] == 660
    report = rag_costs(e)
    assert report["retry_limit_exceeded"] and not report["pairs"]


def test_two_missing_reviews_block_coverage_once(e):
    jobs, first, last = chain(e)
    put(
        e,
        *jobs,
        *[
            task(
                e,
                n,
                kind="analyze",
                attempts=[],
                history=[],
                status="RUNNING",
                advisory={"source": t["task_id"], "branch": "main", "digest": RESULT},
            )
            for n, t in ((70, first), (72, last))
        ],
    )
    [row] = workflows(e)[1]
    assert row["covered"] == 5 and row["closed"] == 6


def test_query_plan(e):
    from worker.store import RETRY_LINKS

    plan = e.db.execute(
        "EXPLAIN QUERY PLAN " + RETRY_LINKS,
        ("demo", 8193),
    )
    assert "jobs_retries" in " ".join(row[-1] for row in plan)


@run
async def test_real_retry_button_records_one_objective(e):
    from worker import center

    from .test_providers import Fake, configure

    agent = Fake("kimi")
    configure(e, agent)
    e.register(e.cwd, "demo")
    first = await submit(e, provider="kimi")
    assert first["status"] == "FAILED"
    center.perform(e, center.Action(action="retry", id=first["task_id"]))
    second = e.task(first["task_id"])["retry_id"]
    await e.live[second]
    assert e.task(second)["status"] == "FAILED" and len(agent.calls) == 2
    [group] = workflows(e)[1]
    assert group["closed"] == 1 and group["retries"] == 1
    assert group["accepted"] == 0 and group["components"][0]["attempts"] == 2


def test_retry_link_and_jobs_share_snapshot(e, monkeypatch):
    import sqlite3
    from contextlib import closing

    jobs, parent, child = chain(e)
    put(
        e,
        *[t for t in jobs if t is not child and t is not parent],
        {k: v for k, v in parent.items() if k != "retry_id"},
    )
    initial = rag_costs(e)
    with closing(
        sqlite3.connect(e.db.execute("PRAGMA database_list").fetchone()[2])
    ) as writer:
        w = lab_lifecycle.Workflows()
        prepare = w.prepare

        def concurrent(db, pid):
            prepare(db, pid)
            with writer:
                writer.execute(
                    "UPDATE jobs SET body=? WHERE id=?",
                    (json.dumps(parent), parent["task_id"]),
                )
                writer.execute(
                    "INSERT INTO jobs VALUES (?,?,?)",
                    (child["task_id"], pid, json.dumps(child)),
                )

        monkeypatch.setattr(w, "prepare", concurrent)
        lab_metrics.cohorts(e, "demo", workflows=w)
        assert w.rag_report() == initial
    assert rag_costs(e)["retries"] == 1
    assert not e.db.in_transaction


def test_read_only_previous_schema(e):
    jobs, _, _ = chain(e)
    put(e, *jobs)
    expected = rag_costs(e)
    e.db.execute("DROP INDEX jobs_retries")
    e.db.execute("PRAGMA query_only=ON")
    assert rag_costs(e) == expected and expected["retries"] == 1

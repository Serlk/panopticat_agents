"""Synthetic local ledger only. No credentials, guard or model access."""

import json
from unittest.mock import patch

import pytest
from worker import lab_lifecycle, lab_metrics, lab_periods, p100, p100_auto, usage
from worker.engine import Engine

from .test_lab_metrics import RESULT, put, rag_costs, rag_sample, task, workflows
from .test_p100_auto import OK, TEXT, allow, event
from .test_system import e as e  # noqa: PLC0414
from .test_system import run
from .test_task_outputs import check, edit

RUNTIME = "p100-v1:" + "a" * 64
OTHER = "p100-v1:" + "b" * 64


def measured(e, t, runtime=RUNTIME, **fields):
    ticket = claim(e, t)
    finish(
        e,
        t,
        ticket,
        action="extract",
        replay={"ticket": ticket, "runtime": runtime},
        **fields,
    )


def claim(e, t):
    return e.emit(
        "P100_TRIAGE_STARTED",
        t,
        source="p100",
        agent="p100",
        payload={"replay": {"binding": usage.triage_binding(t)}},
    )


def finish(e, t, ticket, **fields):
    return e.emit(
        "TOOL_COMPLETED",
        t,
        source="p100",
        agent="p100",
        key=f"p100-finish:{ticket}",
        payload={
            "tool": "p100_brief",
            "automatic": True,
            "released": True,
            "status": "ok",
            "input_tokens": 31,
            "output_tokens": 7,
            "replay": {"ticket": ticket},
            **fields,
        },
    )


def totals(e):
    return [r for r in usage.breakdown(e) if r["provider"] == "p100"]


@run
async def test_real_admission_preserves_usage_on_revocation(e):
    tid = await edit(e)
    allow(e)
    await check(e, tid, TEXT, 1)

    async def response(body, validate):
        validate()
        [pending] = totals(e)
        assert pending["attempts"] == 1 and not pending["complete"]
        assert pending["input_tokens"] is None
        e.providers.save("p100-root/demo", revoked=True)
        return OK | {"runtime": RUNTIME}

    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", response),
    ):
        await p100_auto.triage(e, event(e), live_config=False)
    [row] = totals(e)
    assert row["source"] == "p100_auto" and row["model"] == p100.MODEL
    assert row["complete"] == row["attempts"] == 1
    assert row["input_tokens"] == 64 and row["output_tokens"] == 9
    assert not p100_auto.hint(e, e.task(tid))
    ledger = lab_lifecycle.diagnostic_costs(e.db, "demo")
    [cost] = lab_lifecycle.diagnostics_for(e.task(tid), ledger)
    assert cost.observed == 73 and cost.failed and cost.complete
    assert cost.runtime == p100_auto.Admission.runtime_key(RUNTIME)
    assert cost.runtime != RUNTIME and "p100-v1:" not in json.dumps(e.events())
    assert "p100-v1:" not in json.dumps(totals(e))
    [raw] = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE dedupe LIKE 'p100-finish:%'"
    ).fetchone()
    assert len(raw.encode()) <= 1024 and RUNTIME not in raw
    assert json.loads(raw)["replay"]["runtime"] == cost.runtime
    assert "ticket" not in json.dumps(e.events())
    assert "hidden-value" not in json.dumps(e.events())


def test_reopen_duplicate_and_legacy(e):
    t = task(e, 2)
    put(e, t)
    ticket = claim(e, t)
    reopened = Engine(e.cfg, e.cwd)
    [pending] = totals(reopened)
    assert pending["source"] == "p100_auto" and pending["attempts"] == 1
    assert pending["complete"] == 0 and pending["model"] == "UNKNOWN"
    assert workflows(reopened)[1][0]["covered"] == 0
    assert finish(reopened, t, ticket)
    assert not finish(reopened, t, ticket, input_tokens=500)
    reopened.emit(
        "P100_DIAGNOSTIC", t, source="p100", agent="p100", payload={"lines": [1]}
    )
    for auto in (False, True):
        reopened.emit(
            "TOOL_COMPLETED",
            project="demo",
            source="p100",
            payload={
                "tool": "p100_brief",
                "automatic": auto,
                "status": "ok",
                "input_tokens": 2,
                "output_tokens": 3,
            },
        )
    rows = {r["source"]: r for r in totals(reopened)}
    assert (
        rows["p100_auto"]["attempts"] == 2 and rows["p100_auto"]["input_tokens"] == 33
    )
    assert rows["p100_brief"]["attempts"] == 1
    assert totals(reopened) == totals(e)
    _, [group] = workflows(reopened)
    assert group["covered"] == group["closed"] == 1 and group["switched"] == 0
    assert group["components"][-1]["tokens"] == 38
    reopened.emit("P100_TRIAGE_STARTED", t, source="p100", agent="p100")
    assert workflows(reopened)[1][0]["covered"] == 0
    assert totals(reopened) == list(rows.values())


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "cooling"},
        {"status": "unconfirmed"},
        {"status": "thermal_stop"},
        {"output_tokens": True},
        {"input_tokens": 4097},
        {"output_tokens": None},
        {"replay": {"ticket": False}},
        {"automatic": False},
        {"status": "ok", "input_tokens": -1},
    ],
)
def test_gaps_beat_assumed_savings(e, reply):
    jobs = rag_sample(e)
    put(e, *jobs)
    t = jobs[-1]
    finish(e, t, claim(e, t), **reply)
    result = rag_costs(e)
    assert not result["pairs"] and result["gaps"]["missing_usage"] == 1
    [group] = workflows(e)[1]
    assert group["covered"] == 6 and group["closed"] == 7
    [row] = totals(e)
    assert row["complete"] == 0 and row["attempts"] == 1


@pytest.mark.parametrize("reason", ["busy", "locked", "cooldown", "ram"])
def test_known_preflight_refusal(e, reason):
    t = task(e, 8)
    put(e, t)
    finish(e, t, claim(e, t), status=reason)
    assert not totals(e)
    assert workflows(e)[1][0]["covered"] == 1


def test_review_and_parent_costs_are_separate_from_credit(e):
    jobs = rag_sample(e)
    t = jobs[3]
    review = task(
        e,
        40,
        kind="analyze",
        status="COMPLETED",
        advisory={"source": t["task_id"], "branch": "main", "digest": RESULT},
    )
    put(e, review, *jobs)
    for job in (review, t):
        measured(e, job)
    w = lab_lifecycle.Workflows()
    cohorts = lab_metrics.cohorts(e, "demo", workflows=w)
    assert {c["provider"] for c in cohorts} == {"codex"}
    [pair] = w.rag_report()["pairs"]
    assert pair["enabled"]["accepted"] == 3
    assert pair["components"][-1] == {
        "provider": "p100",
        "model": p100.MODEL,
        "enabled": 76,
        "disabled": 0,
    }
    assert pair["components"][0]["enabled"] == 410
    [group] = w.result()
    assert group["switched"] == 0 and group["accepted"] == 6
    cloud, local = group["components"]
    assert cloud["reviews"] == 1 and cloud["review_tokens"] == 50
    assert local["tokens"] == 76 and local["reviews"] == 0 and local["attempts"] == 2
    assert w.result() == [group] and w.rag_report()["pairs"] == [pair]


@pytest.mark.parametrize(
    "runtime", [None, 0, False, {}, RUNTIME + "a", "p100-v2:" + "a" * 64, OTHER]
)
def test_unconfirmed_or_mixed_diagnostic_runtime_hides_rag_comparison(e, runtime):
    jobs = rag_sample(e)
    put(e, *jobs)
    measured(e, jobs[0])
    measured(e, jobs[-1], runtime)
    report = rag_costs(e)
    assert not report["pairs"] and report["gaps"]["environment"] == 1
    [group] = workflows(e)[1]
    part = group["components"][-1]
    assert part["tokens"] == 76 and part["runtime_reports"] == 1 + int(runtime == OTHER)
    assert "p100-v1:" not in json.dumps([report, group])


@pytest.mark.parametrize(
    "changed", ["same", "legacy", "driver", "swapped", "incomplete"]
)
def test_runtime_effect_on_period_estimate(e, changed):
    from .test_lab_periods import shifted_jobs

    jobs = shifted_jobs()
    for i in (0, 60):
        for j in range(3):
            runtime = RUNTIME if j < 2 else OTHER
            if i:
                if changed == "driver":
                    runtime = OTHER
                elif changed == "swapped":
                    runtime = OTHER if j < 2 else RUNTIME
                elif changed == "legacy":
                    runtime = None
            measured(
                e,
                jobs[i],
                runtime,
                input_tokens=31 if not i else 11,
                output_tokens=None if changed == "incomplete" and i else 7,
            )
    reopened = Engine(e.cfg, e.cwd)
    result = lab_periods.project_rows(
        "demo",
        jobs,
        {},
        10,
        100,
        200,
        diagnostics=lab_lifecycle.diagnostic_costs(reopened.db, "demo"),
    )
    [g] = result["groups"]
    assert RUNTIME not in json.dumps(result) and not g["deltas"]
    p = g["current"]["components"][-1]
    assert p["runtime_reports"] == (0 if changed == "legacy" else 3)
    assert p["tokens"] == (33 if changed == "incomplete" else 54)
    if changed == "same":
        fixed = g["fixed_mix"]
        assert fixed["status"] == "ESTIMATE"
        gpu = fixed["components"][-1]
        assert gpu["provider"] == "p100" and gpu["previous"] == pytest.approx(114 / 60)
        assert gpu["estimate"] == pytest.approx(2 * 54 / 60)
        assert gpu["contributions"] == pytest.approx(
            {
                "initial": 0,
                "repeat": 0,
                "review": 0,
                "diagnostic": -6 / 60,
                "acceptance": 0,
            }
        )
    elif changed == "legacy":
        assert g["fixed_mix"] == {"status": "UNVERIFIED_DIAGNOSTIC"}
        assert "environment" in g["gaps"]
    elif changed in ("driver", "swapped"):
        assert g["fixed_mix"] == {"status": "DIFFERENT_ENVIRONMENTS"}
    else:
        assert g.get("fixed_mix", {}).get("status") != "ESTIMATE"


@pytest.mark.parametrize("drift", [False, True])
def test_runtime_controls_direct_cost_delta(e, drift):
    from .test_lab_periods import job

    jobs = [job(i, 10 if i < 20 else 100) for i in range(40)]
    measured(e, jobs[0])
    measured(e, jobs[-1], OTHER if drift else RUNTIME, input_tokens=21)
    report = lab_periods.project_rows(
        "demo",
        jobs,
        {},
        10,
        100,
        200,
        diagnostics=lab_lifecycle.diagnostic_costs(e.db, "demo"),
    )
    [group] = report["groups"]
    if drift:
        assert (
            not group["deltas"]
            and group["fixed_mix"]["status"] == "DIFFERENT_ENVIRONMENTS"
        )
    else:
        assert group["deltas"][-1]["change"] == pytest.approx(-10 / 20)
        assert group["deltas"][-1]["contributions"]["diagnostic"] == -0.5


def test_cross_project_and_identity(e):
    t = task(e, 2)
    put(e, t)
    finish(e, t | {"project": "other"}, claim(e, t))
    assert workflows(e)[1][0]["covered"] == 0
    assert totals(e)[0]["input_tokens"] is None
    other = t | {"project": "other"}
    finish(e, other, claim(e, other))
    for altered in (t | {"root": "different"}, t | {"created": 53}):
        finish(e, altered, claim(e, altered))
    [group] = workflows(e)[1]
    assert (
        group["components"][-1]["tokens"] == 0
        and group["components"][-1]["reported"] == 0
    )
    assert group["components"][-1]["attempts"] == 1
    assert not list(
        lab_lifecycle.diagnostics_for(t, lab_lifecycle.diagnostic_costs(e.db, "third"))
    )


def test_periods_follow_original_and_preserve_counts(e):
    from .test_lab_periods import job

    first = job(1, 90, 30) | {"project": "demo"}
    second = job(2, 110, 50) | {"project": "demo"}
    first.update(status="FAILED", retry_id=second["task_id"])
    first["attempts"][0]["failed"] = True
    finish(e, second, claim(e, second))

    def report():
        return lab_periods.project_rows(
            "demo",
            [first, second],
            {},
            10,
            100,
            200,
            diagnostics=lab_lifecycle.diagnostic_costs(e.db, "demo"),
        )["groups"][0]

    group = report()
    old = group["previous"]
    assert old["objectives"] == old["accepted"] == old["retries"] == 1
    assert old["switched"] == 0 and group["current"]["components"] == []
    assert old["components"][-1]["per_accepted"] == 38
    claim(e, first)
    assert all(c["per_accepted"] is None for c in report()["previous"]["components"])


def test_lookup_uses_partial_and_unique_indexes(e):
    for suffix, args in (("", ()), (" AND c.project_id=?", ("demo",))):
        plan = " ".join(
            row[-1]
            for row in e.db.execute(
                "EXPLAIN QUERY PLAN " + usage.TRIAGE_SQL + suffix, args
            )
        )
        assert "p100_triage_ledger" in plan and "SEARCH f USING INDEX" in plan


@run
async def test_budget_counts_preflight_and_suppresses_truncated_totals(e):
    from .test_lab_periods import OP, URL, seed
    from .test_rag_reports import client, pair

    e.daemon = True
    t = seed(e, "demo", 11, 125)
    finish(e, t, claim(e, t))
    other = t | {"project": "other"}
    finish(e, other, claim(e, other))
    with patch.object(lab_lifecycle, "MAX_DIAGNOSTICS", 1):
        assert workflows(e)[1][0]["covered"] == 1
        finish(e, t, claim(e, t), status="busy")
        with pytest.raises(usage.TriageLimit):
            lab_lifecycle.diagnostic_costs(e.db, "demo")
        assert workflows(e)[1][0]["covered"] == 0
        async with client(e) as c:
            c.headers["x-csrf"] = await pair(e, c, "control")
            assert (await c.post(URL, json=OP)).status_code == 409
        assert sum(row["attempts"] for row in totals(e)) == 2


def test_receipt_identity_does_not_inherit_the_worker_session(e):
    t = task(e, 2, sid="worker-sid")
    subject = p100_auto.Admission(e, t, {}, 1).subject
    assert subject == {"project": "demo", "task_id": t["task_id"]}


def test_conflicting_diagnostic_binding_is_private_but_blocks_coverage(e):
    from .test_lab_periods import job

    jobs = [job(i, 10 if i < 21 else 100, 90) for i in range(42)]

    def report():
        return lab_periods.project_rows(
            "demo",
            jobs,
            {},
            10,
            100,
            200,
            diagnostics=lab_lifecycle.diagnostic_costs(e.db, "demo"),
        )["groups"][0]

    measured(e, jobs[-1] | {"project": "other"})
    assert report()["deltas"]
    measured(e, jobs[-1] | {"root": "unrelated"}, input_tokens=3947)
    out = report()
    assert out["gaps"] == ["ledger"] and out["deltas"] == []
    assert out["current"]["covered"] == 20
    assert out["current"]["eligibility"]["gaps"] == {"ledger": 1}
    assert out["previous"]["eligibility"]["ready"] == 21
    assert out["current"]["components"][0]["per_accepted"] is None
    assert all(
        value not in json.dumps(out) for value in ("3947", "p100", "unrelated", RUNTIME)
    )
    t = task(e, 987)
    put(e, t)
    measured(e, t)
    measured(e, t | {"created": 53}, input_tokens=3947)
    [group] = workflows(e)[1]
    assert group["covered"] == 0 and group["components"][-1]["tokens"] == 38


def benchmark():
    """Warm SQLite projection only. Never open an operator database or GPU."""
    import os
    import statistics
    import tempfile
    import time
    import tracemalloc
    from pathlib import Path

    from .test_system import fixture

    if os.environ.get("TEST_ISOLATION") != "1":
        raise RuntimeError("Run with TEST_ISOLATION=1")
    with tempfile.TemporaryDirectory() as d:
        engine = fixture(Path(d))
        tasks = [task(engine, i) for i in range(100)]
        with engine.transaction():
            for i in range(1000):
                t = tasks[i % 100]
                measured(engine, t)

        def sample():
            ledger = lab_lifecycle.diagnostic_costs(engine.db, "demo")
            assert len(ledger) == 100 and sum(map(len, ledger.values())) == 1000
            assert all(
                spend.runtime == RUNTIME
                for entries in ledger.values()
                for _, spend in entries
            )
            assert (
                sum(
                    s.observed
                    for item in tasks
                    for s in lab_lifecycle.diagnostics_for(item, ledger)
                )
                == 38000
            )

        def measure():
            sample()
            times = []
            for _ in range(20):
                start = time.perf_counter()
                sample()
                times.append(1000 * (time.perf_counter() - start))
            tracemalloc.start()
            sample()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(
                "events",
                engine.db.execute("SELECT COUNT(*) FROM events").fetchone()[0],
                "p50/p95 ms",
                round(statistics.median(times), 2),
                round(sorted(times)[18], 2),
                "python peak KiB",
                round(peak / 1024),
            )

        measure()
        with engine.transaction():
            engine.db.execute("""
                WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<100000)
                INSERT INTO events(project_id,task_id,source,event_type,sanitized_payload)
                SELECT 'demo',i,'worker','TASK_PROGRESS','{}' FROM n
            """)
        measure()
        engine.db.close()


if __name__ == "__main__":
    benchmark()

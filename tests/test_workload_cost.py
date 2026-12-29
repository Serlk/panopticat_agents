"""Disposable worker jobs only, no provider clients or real project data."""

import json

import pytest
from worker import center, lab_metrics, query_stats, rag_advisor, usage, workload_cost

from .test_lab_metrics import RESULT, put, task
from .test_monitor_history import paired
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

LINK = {"source": "a" * 32, "digest": RESULT}
OBSERVATIONS = dict.fromkeys(query_stats.COUNTS, 0) | {
    "surface": "mcp",
    "family": "count",
    "n": 6,
    "ms": 6000,
    "peak": 1,
    "repeats": 0,
    "end": 100,
}
SAMPLE = {
    "order_digest": rag_advisor.signature("demo", OBSERVATIONS),
    "rag_sample": OBSERVATIONS,
}


def test_partition_and_scope(e):
    put(
        e,
        task(e, 2, role="code_reviewer", advisory=LINK | {"analysis": RESULT}),
        task(e, 4, role="code_reviewer", advisory=LINK),
        task(e, 6, **SAMPLE),
        task(e, 8, order_digest=RESULT),
        task(e, 10, triage={"signature": RESULT}),
        task(e, 12, role="security_reviewer"),
        task(e, 14, task="Panopticat · triage do-not-export", status="REVIEW_PENDING"),
        task(e, 16, advisory=LINK, order_digest=RESULT),
        task(e, 18, project="elsewhere"),
        task(e, 20, root="/moved"),
    )
    rows = lab_metrics.cohorts(e, "demo")
    seen = []
    for row in rows:
        buckets = row["cost_by_source"]
        seen.extend(buckets)
        for part in buckets.values():
            assert part["attempts"] == part["reported"] == part["complete"] == 1
            assert part["tokens"] == 50 and part["seconds"] == 6
        for key, base in (
            ("attempts", "attempts"),
            ("tokens", "known_tokens"),
            ("complete", "fully_measured_attempts"),
            ("reported", "measured_attempts"),
            ("seconds", "seconds"),
            ("timed", "timed_attempts"),
            ("failed", "failed_attempts"),
        ):
            assert sum(b[key] for b in buckets.values()) == row[base]
    assert sorted(seen) == sorted(
        [
            "ANALYSIS_REVIEW",
            "CHANGE_REVIEW",
            "RAG_ADVISOR",
            "ORDER_FALLBACK",
            "TRIAGE",
            "REVIEW",
            "PRIMARY",
            "UNKNOWN",
        ]
    )
    assert "do-not-export" not in json.dumps(rows)


@pytest.mark.parametrize(
    "markers",
    [
        {"advisory": {"analysis": True}},
        {"triage": {}},
        {"rag_sample": {"n": 1}},
        {"order_digest": "rag-v1:" + RESULT},
        {"order_digest": RESULT, "role": "code_reviewer"},
        {"order_digest": RESULT, "triage": {"signature": RESULT}},
        {"advisory": LINK | {"analysis": ""}},
    ],
)
def test_ambiguous_never_inferred(markers):
    assert workload_cost.source(markers) == "UNKNOWN"


def test_retries_unknown_and_observed_zero(e):
    row = task(e, 2, **SAMPLE)
    last = row["attempts"][0]
    row["attempts"] = [
        dict(last, at=10, end=11, failed=True, transport_usage={"input_tokens": 11}),
        dict(last, at=11, end=12, failed=True, transport_usage=None),
        last,
        {"at": 19, "model": "fixture", "provider": "kimi"},
        {
            "at": 20,
            "end": 21,
            "provider": "strata",
            "model": "fixture",
            "transport_usage": {"input_tokens": 0, "output_tokens": 0},
        },
    ]
    put(e, row)
    codex, kimi, strata = (
        r["cost_by_source"]["RAG_ADVISOR"] for r in lab_metrics.cohorts(e, "demo")
    )
    assert codex == {
        "attempts": 3,
        "reported": 2,
        "complete": 1,
        "tokens": 61,
        "failed": 2,
        "failed_reported": 1,
        "failed_tokens": 11,
        "seconds": 8,
        "timed": 3,
    }
    assert kimi["tokens"] is kimi["seconds"] is None
    assert strata["tokens"] == 0 and strata["complete"] == 1


def test_advisor_total_requires_whole_closed_comparable_history(e):
    row = task(e, 2, status="COMPLETED", **SAMPLE)
    last = row["attempts"][0]
    earlier = dict(last, at=10, end=12, failed=True)
    row["attempts"].insert(0, earlier)
    assert workload_cost.advisor_cost(row) == {
        "attempts": 2,
        "complete_attempts": 2,
        "tokens": 100,
    }
    for fields in (
        {"model": "other"},
        {"provider": "kimi"},
        {"usage_incomplete": True},
        {"end": 13},
        {"transport_usage": None},
    ):
        assert (
            workload_cost.advisor_cost(row | {"attempts": [earlier | fields, last]})[
                "tokens"
            ]
            is None
        )
    assert workload_cost.advisor_cost(row | {"status": "RUNNING"})["tokens"] is None
    assert workload_cost.advisor_cost(row | {"attempts": []})["tokens"] is None


@run
async def test_history_in_authenticated_project_snapshot(e):
    job = task(e, 2, role="code_reviewer", advisory=LINK)
    job["attempts"][0].pop("transport_usage")
    current = task(e, 4, role="code_reviewer", advisory=LINK)
    put(e, job, current)
    for record in (job, current):
        e.emit(
            "TURN_COMPLETED",
            record,
            at=19,
            source="codex",
            payload={"input_tokens": 10, "output_tokens": 9, "usage_incomplete": True},
        )
    e.emit(
        "TURN_COMPLETED",
        job,
        project="foreign",
        at=20,
        source="codex",
        payload={"input_tokens": 10, "output_tokens": 1000},
    )
    [worker] = usage.breakdown(e)
    assert worker["complete"] == 1 and worker["measured"] == 2
    assert worker["output_tokens"] == 19
    assert "transport_usage" not in e.get(job["task_id"])["attempts"][0]
    app = center.app_for(e)
    async with paired(e, app, "control") as client, paired(e, app, "read") as reader:
        assert (await reader.get("/api/lab/demo")).status_code == 403
        response = await client.get("/api/lab/demo")
        assert response.status_code == 200
        [row] = response.json()["efficiency"]
        assert row["cost_by_source"]["CHANGE_REVIEW"]["tokens"] == 69
        assert row["known_tokens"] == 69
        assert (
            row["cost_by_source"]["CHANGE_REVIEW"]["complete"]
            == row["fully_measured_attempts"]
            == 1
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"project": "foreign"},
        {"order_digest": "rag-v1:" + RESULT},
        {"triage": {"signature": RESULT}},
        {"rag_sample": OBSERVATIONS | {"n": 10}},
        {"rag_sample": {"private": "x"}},
    ],
)
def test_unbound_sample_is_not_attributed_to_advisor(e, fields):
    entry = task(e, 2, status="COMPLETED", **SAMPLE) | fields
    assert workload_cost.source(entry) == "UNKNOWN"
    assert workload_cost.advisor_cost(entry)["tokens"] is None


def test_missing_dispatch_does_not_claim_full_advisor_coverage(e):
    entry = task(e, 2, status="COMPLETED", **SAMPLE)
    entry["history"].insert(0, [10, "RUNNING", ""])
    assert workload_cost.advisor_cost(entry) == {
        "attempts": None,
        "complete_attempts": None,
        "tokens": None,
    }


def test_ambiguous_historical_reports_do_not_override_each_other():
    old = {"provider": "codex", "at": 1, "end": 2}
    events = [
        (2.1, {"input_tokens": 10}),
        (2.2, {"input_tokens": 10}),
        (3, {"input_tokens": 2}),
    ]
    assert usage.with_legacy_counts(old, [old], 0, events) is old
    assert (
        usage.with_legacy_counts(old, [old, {"at": 3}], 0, events)["transport_usage"][
            "input_tokens"
        ]
        == 10
    )
    assert "transport_usage" not in old

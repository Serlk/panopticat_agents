"""Contract checks for the read-only shadow policy and project report."""

import json
import time

import pytest

from worker import lab_metrics, order, query_stats, shadow_policy

from .test_lab_metrics import put, task
from .test_order import add, request, sample
from .test_system import e as e  # noqa: PLC0414

CATEGORY = "routine_implementation"
BASELINE = shadow_policy.PolicyVersion(
    provider="codex", model="fixture-codex", config_sha256="b" * 64
)
CHALLENGER = shadow_policy.PolicyVersion(
    provider="kimi", model="fixture-kimi", config_sha256="c" * 64
)
MANIFEST = shadow_policy.Comparison(
    project="demo",
    category=CATEGORY,
    complexity="small",
    baseline=BASELINE,
    challenger=CHALLENGER,
    evidence_sha256="e" * 64,
)


def cohort(policy, accepted, *, evaluated=100, **extra):
    return {
        "provider": policy.provider,
        "model": policy.model,
        "category": CATEGORY,
        "complexity": "small",
        "background": False,
        "tasks": 100,
        "outcome_samples": evaluated,
        "accepted": accepted,
        "first_pass_samples": evaluated,
        "first_pass": accepted,
        "attempts": 100,
        **extra,
    }


def compare(*rows, **options):
    return shadow_policy.compare(
        MANIFEST,
        rows,
        **({"project": "demo", "eligible_provider_ids": {"codex", "kimi"}} | options),
    )


def test_deterministic_comparison_with_exact_cohorts():
    baseline = cohort(BASELINE, 40, lower=1.0, upper=1.0)
    candidate = cohort(CHALLENGER, 95, lower=0.0, upper=0.0)
    noise = (
        cohort(CHALLENGER, 100, model="another-model"),
        cohort(CHALLENGER, 100, category="testing"),
        cohort(CHALLENGER, 100, complexity="normal"),
        cohort(CHALLENGER, 100, background=True),
        cohort(CHALLENGER, 100, provider="unlisted"),
    )
    result = compare(baseline, candidate, *noise)
    assert result == compare(*noise, candidate, baseline)
    assert result["decision"] == "PROPOSE_REPLAY"
    assert result["basis"] == "historical_observational"
    assert result["observed_first_pass_no_lower"]
    assert result["baseline"]["quality_interval_95"] == list(
        lab_metrics.wilson(40, 100)
    )
    assert result["challenger"]["known_tokens"] is None
    assert len(result["manifest_sha256"]) == 64
    assert compare(baseline, candidate, candidate)["decision"] == "UNMATCHED_COHORTS"


def test_reject_insufficient_or_inconsistent_evidence():
    good = cohort(CHALLENGER, 95)
    assert (
        compare(cohort(BASELINE, 4, evaluated=19, tasks=19), good)["decision"]
        == "INSUFFICIENT_EVIDENCE"
    )
    assert (
        compare(cohort(BASELINE, 4, evaluated=60), good)["decision"]
        == "INSUFFICIENT_EVIDENCE"
    )
    assert (
        compare(cohort(BASELINE, 95, evaluated=75), good)["decision"]
        == "UNMATCHED_COHORTS"
    )
    assert (
        compare(cohort(BASELINE, 40), cohort(CHALLENGER, 38))["decision"]
        == "KEEP_BASELINE"
    )
    assert (
        compare(cohort(BASELINE, 40), cohort(CHALLENGER, 90, first_pass=39))["decision"]
        == "KEEP_BASELINE"
    )


def test_policy_admissibility_precedes_access_to_evidence():
    class Unavailable:
        def __iter__(self):
            raise AssertionError("ineligible comparisons must never read cohorts")

    assert shadow_policy.compare(
        MANIFEST, Unavailable(), project="demo", eligible_provider_ids={"codex"}
    ) == {
        "version": 1,
        "mode": "SHADOW",
        "basis": "historical_observational",
        "decision": "INELIGIBLE",
    }
    with pytest.raises(ValueError, match="foreign comparison"):
        compare(project="other")


def test_report_counts_only_real_project_evidence(e):
    add(e, "PRIVATE_BOARD_PHRASE")
    add(e, "private_board_phrase")
    marker = sample(e, "duplicate")
    decision = request(marker["digest"])
    order.decide(e, decision)
    run = task(e, 1, iterations=1)
    run["attempts"].insert(
        0,
        {
            "provider": "codex",
            "model": "fixture",
            "at": 11,
            "end": 12,
            "failed": True,
            "reason": "timeout",
        },
    )
    put(e, run, task(e, 4, project="other", iterations=1))
    e.emit(
        "TASK_COALESCED",
        source="orchestrator",
        project="demo",
        payload={"comment": "SECRET_PAYLOAD"},
    )
    e.emit("TASK_COALESCED", source="orchestrator", project="other")
    now = time.time()
    e.emit(
        "TASK_COALESCED",
        source="orchestrator",
        project="demo",
        at=now - 40 * query_stats.DAY,
    )
    e.emit("TASK_COALESCED", source="memory", project="demo")
    for project, query in [
        ("demo", "EXAMPLE_PRIVATE_QUERY"),
        ("demo", "example_private_query"),
        ("other", "example_private_query"),
    ]:
        query_stats.record(
            e,
            project,
            "panel",
            "search",
            query,
            {"limited": True, "untrusted_matches": []},
            time.monotonic(),
        )
    db_before = e.db.total_changes
    cohorts = lab_metrics.cohorts(e, "demo")
    report = shadow_policy.report(e, "demo", cohorts)
    assert e.db.total_changes == db_before
    assert {row["code"]: row["count"] for row in report["findings"]} == {
        "ACKNOWLEDGED_DUPLICATES": 1,
        "EXACT_READS_COALESCED": 1,
        "REPEATED_SEARCHES": 1,
        "EMPTY_SEARCHES": 2,
        "LIMITED_SEARCHES": 2,
        "TIMEOUT_ATTEMPTS": 1,
        "FAILED_ATTEMPTS": 1,
        "PROVIDER_HANDOFFS": 1,
        "REWORKED_TASKS": 1,
    }
    assert all(row["stage"] == "OBSERVED" for row in report["findings"])
    diag = report["diagnostics"]
    assert (
        diag["query_samples"],
        diag["reported_context_bytes"],
        diag["review_wait_seconds"],
    ) == (2, 100, 6)
    result = json.dumps(report)
    for private in [
        "PRIVATE_BOARD_PHRASE",
        "example_private_query",
        "SECRET_PAYLOAD",
        str(e.cwd),
    ]:
        assert private.casefold() not in result.casefold()
    order.decide(e, request(marker["digest"], "undo", decision.request_id))
    assert all(
        row["code"] != "ACKNOWLEDGED_DUPLICATES"
        for row in shadow_policy.report(e, "demo", cohorts)["findings"]
    )


def test_empty_measurements_and_invalid_project(e):
    e.register(e.cwd, "demo")
    result = shadow_policy.report(e, "demo", [])
    assert result["findings"] == []
    assert result["diagnostics"]["reported_context_bytes"] is None
    assert result["diagnostics"]["review_wait_seconds"] is None
    with pytest.raises(ValueError, match="inactive project"):
        shadow_policy.report(e, "unknown", [])


def test_event_window_reads_only_the_bounded_global_tail(e, monkeypatch):
    e.register(e.cwd, "demo")
    monkeypatch.setattr(shadow_policy, "EVENT_TAIL", 2)
    for project in ("demo", "demo", "other"):
        e.emit("TASK_COALESCED", source="orchestrator", project=project)
    result = shadow_policy.report(e, "demo", [])
    assert [row["count"] for row in result["findings"]] == [1]
    assert result["diagnostics"]["global_event_tail_limit"] == 2

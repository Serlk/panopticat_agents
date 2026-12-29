"""No saved user history. Simulate both assignment orders and gate evidence."""

import json

import pytest

from worker import supervision, usage

from .test_lab_metrics import sample_environment, task
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit

BASE = "a" * 40
RESULT = "b" * 64


def attempt(provider, cost=None, at=10):
    model = provider + "-fixture"
    a = {
        "provider": provider,
        "at": at,
        "end": at + 1,
        "failed": False,
        "assigned_base": BASE,
        "assigned_model": model,
        "model": model,
        "profile_version": 1,
        "rag_assigned": True,
        "environment_schema": 1,
        "execution_env": sample_environment()
        | {"signature": ("1" if provider == "codex" else "2") * 64},
    }
    if cost is not None:
        a["transport_usage"] = {"input_tokens": cost - 10, "output_tokens": 10}
    return a


def read(n, provider="codex", cost=None):
    t = {
        "task_id": str(n),
        "project": "demo",
        "root": "/private",
        "history_binding": "r1",
        "history_policy": "d" * 64,
        "repository_id": "repo",
        "base_revision": BASE,
        "branch": "main",
        "paths": ["private.py"],
        "owner": provider,
        "provider": provider,
        "kind": "analyze",
        "phase": "analyze",
        "category": "source_analysis",
        "complexity": "normal",
        "risk": "normal",
        "mode": "SAFE",
        "role": "researcher",
        "status": "COMPLETED",
        "attempts": [attempt(provider, cost)],
        "summary": "ok",
        "base_hash": RESULT,
        "result_revision": RESULT,
    }
    t["operator_rating"] = {"stamp": supervision.stamp(t), "value": 1}
    return t


def cohort():
    return [read(i, cost=100) for i in range(3)] + [
        read(i, "kimi") for i in range(3, 6)
    ]


def review(parent, n, cost):
    t = read(n, cost=cost)
    t.update(
        role="code_reviewer",
        advisory={
            "source": parent["task_id"],
            "branch": "main",
            "base": BASE,
            "digest": RESULT,
        },
    )
    return t


def failure(n=6):
    t = read(n, "kimi")
    t["attempts"][0]["failed"] = True
    t["attempts"].append(attempt("codex", 400, 12) | {"failed": True})
    t.update(owner="codex", status="FAILED")
    return t


def compare(jobs):
    return usage.comparison(jobs)[0]


def test_failed_takeover_reverses_the_sign_and_measured_scope_is_private():
    jobs = cohort() + [failure()]
    row = compare(jobs)
    assert row["matched"] == 4 and row["accepted"] == 3 and row["direct_accepted"] == 3
    assert row["actual"] == row["fallback_tokens"] == 400
    assert row["baseline"] - row["actual"] == -100
    assert "private" not in json.dumps(row) and BASE not in json.dumps(row)
    assert row == compare(reversed(jobs))


def test_direct_to_kimi_and_paid_rounds_follow_first_assignment():
    jobs = cohort()
    other = read("switch", cost=120)
    other["attempts"][0]["failed"] = True
    other["attempts"].append(attempt("kimi", at=12))
    other.update(owner="kimi", status="FAILED")
    old = review(jobs[-1], "old", 30)
    old["advisory"]["digest"] = "c" * 64
    old["status"] = "FAILED"
    jobs.extend(
        [other, old, review(jobs[0], "direct", 60), review(jobs[3], "current", 45)]
    )
    row = compare(jobs)
    assert row["matched"] == 3 and row["direct_closed"] == 4
    assert (row["baseline"], row["actual"], row["review_tokens"]) == (480, 75, 135)


@pytest.mark.parametrize(
    "field,value",
    [
        ("history_policy", "e" * 64),
        ("history_binding", "other"),
        ("paths", ["other.py"]),
        ("repository_id", "other"),
        ("branch", "topic"),
        ("role", "developer"),
        ("depends_on", ["extra"]),
        ("restrictions", {"max_workers": 1}),
        ("required_tools", ["make"]),
        ("shared_scope", True),
    ],
)
def test_comparable_common_scope(field, value):
    jobs = cohort()
    jobs[0][field] = value
    assert compare(jobs)["matched"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("rag_assigned", False),
        ("assigned_base", "d" * 40),
        ("profile_version", 2),
        ("execution_env", None),
        ("assigned_model", "UNKNOWN"),
        ("usage_incomplete", True),
    ],
)
def test_one_missing_or_different_observation_is_not_a_match(field, value):
    jobs = cohort()
    jobs[0]["attempts"][0][field] = value
    assert compare(jobs)["matched"] == 0


def test_controls_cannot_be_cherry_picked_even_if_both_have_enough_data():
    jobs = cohort() + [read(i, cost=550) for i in range(7, 10)]
    for t in jobs[-3:]:
        t["attempts"][0]["execution_env"]["commands"] += 1
    assert compare(jobs)["gaps"]["environment"] == 3
    for t in jobs[-3:]:
        t["attempts"][0].update(
            execution_env=sample_environment() | {"signature": "1" * 64},
            model="other",
            assigned_model="other",
        )
    assert compare(jobs)["gaps"]["model"] == 3
    assert compare(jobs)["matched"] == 0


def test_review_exact_identity_and_dropped_review_cannot_confirm_rating():
    jobs = cohort()
    parent = jobs[-1]
    del parent["operator_rating"]
    r = review(parent, "judged", 95)
    stamp = supervision.analysis_stamp(parent)
    r["advisory"]["analysis"] = stamp
    r["analysis_verdict"] = 1
    parent["codex_rating"] = {"task": "judged", "stamp": stamp, "value": 1}
    assert compare(jobs + [r])["actual"] == 95
    for bad in (
        {"task_id": "other"},
        {"analysis_verdict": -1},
        {"status": "QUEUED"},
        {"advisory": r["advisory"] | {"digest": "f" * 64}},
    ):
        assert compare(jobs + [r | bad])["matched"] == 0


def test_missing_or_unjudged_attempts_do_not_make_other_costs_disappear():
    jobs = cohort() + [failure()]
    jobs[-1]["attempts"][-1]["usage_incomplete"] = True
    row = compare(jobs)
    assert row["matched"] == 0 and row["gaps"]["usage"] == 4
    jobs[-1] = read("not-assessed", "kimi")
    del jobs[-1]["operator_rating"]
    assert compare(jobs)["gaps"]["outcome"] == 4
    jobs[-1] = failure()
    jobs[-1]["attempts"][0]["execution_env"] = None
    assert compare(jobs)["gaps"]["environment"] == 4


def test_gate_outcome_survives_rework_but_not_an_unverified_digest(e):
    jobs = []
    for i in range(6):
        t = task(
            e,
            i,
            iterations=2,
            role="developer",
            risk="normal",
            mode="SAFE",
            paths=["app.py"],
            repository_id="repo",
            history_policy="3" * 64,
        )
        t["decision"]["repository"] = "repo"
        a = attempt(t["owner"], 100 if t["owner"] == "codex" else None)
        a["assigned_base"] = t["base_revision"]
        t["attempts"] = [a]
        jobs.append(t)
    assert compare(jobs)["matched"] == 3
    jobs[1]["tests"][0]["revision"] = "f" * 64
    assert compare(jobs)["matched"] == 0


@run
async def test_roundtrip_real_scheduling_two_disjoint_environments(e):
    class Named(Fake):
        def models(self, cfg):
            return [self.id + "-fixture"]

    async def transport(cfg, folder, prompt, sid, execute):
        return (
            None,
            {"summary": "result", "_usage": {"input_tokens": 90, "output_tokens": 10}},
            5,
        )

    configure(e, Named("codex", transport), Named("kimi", transport))
    e.cfg.local_order = False
    for provider in ("codex", "kimi") * 3:
        t = await submit(e, provider=provider, kind="analyze", paths=["app.py"])
        assert t["owner"] == provider and t["status"] == "COMPLETED"
        supervision.rate(e, t["task_id"], supervision.stamp(t), 1)
    row = compare(e.all())
    assert (row["matched"], row["baseline"], row["actual"]) == (3, 300, 0)


def test_missing_assignment_on_failure_holds_back_estimate_legacy_does_not():
    jobs = cohort()
    extra = failure()
    del extra["attempts"][0]["assigned_base"]
    row = compare(jobs + [extra])
    assert row["observed"] == 400 and row["matched"] == 0 and row["gaps"]["scope"] == 4
    for a in extra["attempts"]:
        del a["execution_env"], a["environment_schema"]
    row = compare(jobs + [extra])
    assert (
        row["observed"] == 400 and row["matched"] == 3 and row["gaps"]["history"] == 1
    )


def test_observed_remains_when_model_unknown_and_minimum_three_both_sides():
    jobs = cohort() + [failure()]
    jobs[0]["attempts"][0]["assigned_model"] = "UNKNOWN"
    row = compare(jobs)
    assert row["matched"] == 0 and row["gaps"]["model"] == 4
    assert row["observed"] == 400 and row["covered"] == row["closed"] == 4
    row = compare(cohort()[:-1])
    assert row["matched"] == 0 and row["gaps"]["small"] == 2


def test_denominator_is_accepted_count_in_each_group():
    jobs = cohort() + [read(12, "kimi"), read(13, "kimi"), read(14, cost=79)]
    jobs[-1]["operator_rating"]["value"] = -1
    row = compare(jobs)
    assert row["direct_closed"] == 4 and row["direct_accepted"] == 3
    assert row["accepted"] == 5 and row["baseline"] == 632


def test_manual_retry_keeps_first_owner_and_counts_last_result_and_both_reviews():
    first = failure() | {"retry_id": "again"}
    retry = read("again", cost=100)
    jobs = cohort() + [
        retry,
        first,
        review(first, "old", 30),
        review(retry, "next", 40),
    ]
    row = compare(jobs)
    assert row["closed"] == row["accepted"] == 4
    assert row["control_closed"] == row["direct_accepted"] == 3
    assert row["observed"] == row["actual"] == 570 and row["baseline"] == 400
    assert compare(reversed(jobs)) == row
    retry.update(status="QUEUED", owner="unassigned", attempts=[])
    assert compare(jobs)["matched"] == 0


@pytest.mark.parametrize("target", ["unavailable", "6"])
def test_dangling_retry_or_cycle_is_bounded(target):
    row = compare(cohort() + [failure() | {"retry_id": target}])
    assert not row["matched"] and row["gaps"]["retry"] == 4
    assert row["observed"] == 400


def test_retry_link_cannot_take_a_task_from_a_foreign_root():
    first = failure() | {"retry_id": "foreign"}
    retry = read("foreign", cost=125) | {"root": "/other"}
    row = compare(cohort() + [first, retry])
    assert row["matched"] == 0 and row["observed"] == 400
    assert row["control_observed"] == 425


def test_erased_evidence_is_explicit_and_never_blanks_observed_cost():
    jobs = cohort() + [read(7, cost=110) | {"cleaned": True, "summary": ""}]
    row = compare(jobs)
    assert row["control_observed"] == 410 and row["gaps"]["retention"] == 3
    assert not row["matched"]


def test_an_override_does_not_make_an_untraceable_review_free():
    jobs = cohort()
    jobs[-1]["codex_rating"] = {"task": "lost", "value": -1}
    row = compare(jobs + [review(jobs[-1], "different", 40)])
    assert row["observed"] == 40 and row["covered"] == 2
    assert row["matched"] == 0 and row["gaps"]["usage"] == 3


def test_independent_gate_is_required_for_applied_multi_author_result(e):
    from worker import displacement

    t = task(e, 2)
    t["decision"]["authors"] = t["authors"] = ["codex", "kimi"]
    assert displacement.outcome(t, []) is True
    t["decision"]["reviewer"] = "kimi"
    assert displacement.outcome(t, []) is None
    t["decision"]["reviewer"] = "human"
    t["rollback"] = True
    assert displacement.outcome(t, []) is False


def test_legacy_or_unidentified_codex_never_yields_a_claim(e):
    jobs = cohort()
    # Reflect the current adapter contract without reading a login or running a CLI.
    from worker import adapters

    model = next(iter(adapters.Codex("codex", "Codex").models(e.cfg)), "UNKNOWN")
    assert model == "UNKNOWN"
    for t in jobs[:3]:
        t["attempts"][0].update(assigned_model=model, model=model)
    row = compare(jobs)
    assert row["matched"] == 0 and row["unknown_codex"] == 3
    assert row["control_observed"] == 300 and row["gaps"]["model"] == 3

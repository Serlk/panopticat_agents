"""Bounded comparisons over artificial ledgers, with no live CLI calls."""

import asyncio
import json
import os
import resource
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from worker import lab_periods as periods
from worker import supervision

from .test_displacement import attempt, read, review
from .test_lab_metrics import task
from .test_rag_reports import client, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import fixture, run

URL = "/api/lab/periods/compare"
OP = {"projects": ["demo"], "days": 30, "lag": 0}
DAY = periods.DAY


def job(n, at=10, cost=50, provider="codex"):
    t = read(f"{n:032x}", provider, cost)
    t["created"] = at
    t["attempts"][0].update(at=at + 1, end=at + 3)
    t["operator_rating"]["at"] = at + 4
    return t


def rows(*jobs):
    return periods.project_rows("demo", jobs, {}, 10, 100, 200)


def test_submission_retry_spans_windows_review_joins_once():
    failed = job(1, 90, 30)
    done = job(2, 110, 50)
    failed.update(status="FAILED", retry_id=done["task_id"])
    failed["attempts"][0]["failed"] = True
    later = review(done, "review", 20) | {"created": 210}
    later["attempts"][0].update(at=212, end=214)
    result = rows(later, done, failed)
    assert rows(failed, done, later) == result
    group = result["groups"][0]
    old = group["previous"]
    assert old["objectives"] == old["accepted"] == old["reviews"] == old["retries"] == 1
    assert old["first_pass"] == 0 and old["reworked"] == 1
    assert old["acceptance_seconds"]["p50"] == 24
    assert group["current"]["objectives"] == 0
    [component] = old["components"]
    assert component["tokens"] == component["per_accepted"] == 100
    assert component["review_tokens"] == 20 and component["failed_tokens"] == 30
    del later["attempts"][0]["transport_usage"]
    group = rows(failed, done, later)["groups"][0]
    [part] = group["previous"]["components"]
    assert part["lower"] == 80 and part["per_accepted"] is part["upper"] is None
    assert group["previous"]["covered"] == 0 and "usage" in group["gaps"]
    assert not result["background"]


def test_window_bounds_ambiguous_decisions_and_partial_reports():
    unjudged = job(3, 101, 90)
    unjudged.update(cleaned=True, summary="")
    jobs = [job(1, 9), job(2, 100, 60), unjudged, job(4, 200)]
    current = rows(*jobs)["groups"][0]["current"]
    assert current["accepted"] == current["unjudged"] == 1
    [part] = current["components"]
    assert part["lower"] == 75 and part["upper"] == 150 and part["per_accepted"] is None
    unjudged["status"] = "RUNNING"
    unjudged["attempts"][0]["transport_usage"] = {"input_tokens": 20}
    change = rows(*jobs)["groups"][0]["current"]
    assert change["open"] == 1 and change["unjudged"] == 0
    [part] = change["components"]
    assert part["upper"] is None and part["lower"] == 40 and part["complete"] == 1


def test_failover_and_background_never_pool_token_units():
    t = job(1, 15, 40, "kimi")
    t["attempts"][0]["failed"] = True
    t["attempts"].append(attempt("codex", 80, 25))
    t["owner"] = "codex"
    t["operator_rating"].update(at=28, stamp=supervision.stamp(t))
    triage = job(2, 16, 60) | {"triage": {"signature": "e" * 64}}
    result = rows(t, triage)
    old = result["groups"][0]["previous"]
    assert old["switched"] == 1
    assert old["first_pass"] == 0
    assert [(p["provider"], p["per_accepted"]) for p in old["components"]] == [
        ("codex", 80),
        ("kimi", 40),
    ]
    [other] = result["background"]
    assert other["purpose"] == "TRIAGE" and other["components"][0]["tokens"] == 60
    assert "private" not in json.dumps(result)


def test_comparison_requires_matched_mix_and_full_failure_cost():
    tasks = [job(i, 10 if i < 20 else 100, 100 if i < 20 else 80) for i in range(40)]
    tasks[-1]["status"] = "FAILED"
    result = rows(*tasks)["groups"][0]
    assert not result["gaps"]
    assert result["current"]["settled"] == 20 and result["current"]["accepted"] == 19
    assert result["deltas"][0]["change"] == pytest.approx(1600 / 19 - 100)
    assert result["current"]["acceptance_interval"][0] < 0.95
    tasks[-1]["risk"] = "critical"
    assert "mix" in rows(*tasks)["groups"][0]["gaps"]
    tasks[-1]["risk"] = "normal"
    tasks[-1]["attempts"][0]["usage_incomplete"] = True
    result = rows(*tasks)["groups"][0]
    assert "usage" in result["gaps"] and not result["deltas"]


@pytest.mark.parametrize("target", ["missing", "cycle", "merge"])
def test_broken_retry_graph_suppresses_all_prices(target):
    a, b, c, d = [job(i) for i in range(4)]
    a["retry_id"] = c["task_id"]
    c["retry_id"] = d["task_id"]
    a["status"] = c["status"] = "FAILED"
    if target == "merge":
        b["retry_id"] = c["task_id"]
    else:
        d["retry_id"] = "missing" if target == "missing" else a["task_id"]
    report = rows(a, b, c, d)
    assert report["incomplete"]
    assert report["groups"][0]["previous"]["covered"] == 0
    assert report["groups"][0]["previous"]["components"][0]["per_accepted"] is None


def test_approval_is_not_integration_and_rollback_removes_acceptance(e):
    applied = task(e, 2)
    applied["history"].append([85, "APPLIED", ""])
    old = rows(applied)["groups"][0]["previous"]
    assert old["accepted"] == 1 and old["acceptance_seconds"]["p50"] == 75
    applied["rollback"] = "f" * 40
    old = rows(applied)["groups"][0]["previous"]
    assert old["accepted"] == 0 and old["rollbacks"] == 1


def seed(e, pid, n, cost):
    if pid == "demo":
        root = e.cwd
    else:
        root = e.cwd.parent / pid
        shutil.copytree(e.cwd, root)
        e.cfg.allowed_projects[pid] = e.cfg.allowed_projects["demo"].model_copy(
            update={"path": str(root)}
        )
    e.register(root, pid)
    _, path, binding, policy = periods.scope(e, pid)
    stamp = (int(time.time()) // DAY - 2) * DAY
    t = job(n, stamp, cost) | {
        "project": pid,
        "root": path,
        "history_binding": binding,
        "history_policy": policy,
    }
    e.db.execute("INSERT INTO jobs VALUES(?,?,?)", (t["task_id"], pid, json.dumps(t)))
    return t


@run
async def test_two_projects_post_scope_auth_and_drift(e):
    e.daemon = True
    demo = seed(e, "demo", 11, 125)
    seed(e, "other", 12, 275)
    for i, override in enumerate(
        [
            {"root": "private"},
            {"history_binding": "other"},
            {"history_policy": "other"},
            {"shared_scope": True, "scope_policy": "other"},
        ]
    ):
        key = f"{i + 50:032x}"
        e.db.execute(
            "INSERT INTO jobs VALUES(?,?,?)",
            (key, "demo", json.dumps(demo | override | {"task_id": key})),
        )
    data = OP | {"projects": ["demo", "other"]}
    async with client(e) as c:
        assert (await c.post(URL, json=data)).status_code == 401
        await pair(e, c, "read")
        assert (await c.post(URL, json=data)).status_code == 403
        csrf = await pair(e, c, "control")
        assert (await c.post(URL, json=data)).status_code == 403
        c.headers["x-csrf"] = csrf
        for override in (
            {"days": 1},
            {"lag": -1},
            {"lag": False},
            {"days": 30.0},
            {"projects": ["demo", "demo"]},
            {"projects": ["demo", "missing"]},
            {"projects": ["../"]},
            {"raw": True},
        ):
            assert (await c.post(URL, json=data | override)).status_code == 409
        before = e.db.total_changes
        response = await c.post(URL, json=data)
        assert response.status_code == 200
        assert e.db.total_changes == before
        result = response.json()
        assert (
            result["middle"] - result["start"]
            == result["end"] - result["middle"]
            == 30 * DAY
        )
        assert result["end"] % DAY == 0
        assert [p["incomplete"] for p in result["projects"]] == [True, False]
        assert [
            x["groups"][0]["current"]["components"][0]["tokens"]
            for x in result["projects"]
        ] == [125, 275]
        assert all(
            x not in response.text
            for x in (
                "private",
                str(e.cwd),
                demo["history_binding"],
                demo["task_id"],
                demo["base_revision"],
            )
        )
        with patch.object(periods, "MAX_JOBS", 1):
            assert (await c.post(URL, json=data)).status_code == 409
        original = periods.monitor_history.offload

        async def change(*args):
            result = await original(*args)
            e.db.execute("UPDATE registry SET archived=1 WHERE id='other'")
            return result

        with patch.object(periods.monitor_history, "offload", side_effect=change):
            assert (await c.post(URL, json=data)).status_code == 409
        assert (await c.post(URL, json=data)).status_code == 409
        assert (await c.post(URL, json=OP)).status_code == 200


def test_initial_model_share_cannot_masquerade_as_savings():
    jobs = [job(n, 10 if n < 20 else 100, 100) for n in range(40)]
    for t in jobs[19:39]:
        t["attempts"][0].update(assigned_model="second", model="second")
    g = rows(*jobs)["groups"][0]
    assert g["gaps"] == ["mix"] and not g["deltas"]
    for t in jobs[:18]:
        t["attempts"][0].update(assigned_model="second", model="second")
    g = rows(*jobs)["groups"][0]
    assert [d["change"] for d in g["deltas"]] == [0, 0]


def test_proposals_are_terminal_but_never_count_as_integrations(e):
    t = task(e, 2, status="PROPOSAL_ACCEPTED")
    prev = rows(t)["groups"][0]["previous"]
    assert prev["proposals"] == prev["settled"] == 1
    assert prev["open"] == prev["accepted"] == 0


@pytest.mark.parametrize("field", ["branch", "repository_id", "base_revision"])
def test_mismatched_review_does_not_confirm_a_result(field):
    t = job(1, provider="kimi")
    del t["operator_rating"]
    r = review(t, "judged", 95) | {"created": 15}
    stamp = supervision.analysis_stamp(t)
    r["advisory"]["analysis"] = stamp
    r["analysis_verdict"] = 1
    t["codex_rating"] = {"task": "judged", "stamp": stamp, "value": 1, "at": 19}
    assert rows(t, r)["groups"][0]["previous"]["accepted"] == 1
    r[field] = "different"
    prev = rows(t, r)["groups"][0]["previous"]
    assert prev["unjudged"] == 1 and prev["accepted"] == prev["covered"] == 0


def test_excluded_predecessor_cannot_turn_a_retry_into_a_first_pass(e):
    t = seed(e, "demo", 1, 50)
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        (
            "prior",
            "demo",
            json.dumps(
                t
                | {
                    "task_id": "prior",
                    "history_policy": "previous",
                    "created": 1,
                    "retry_id": t["task_id"],
                    "status": "FAILED",
                }
            ),
        ),
    )
    t.update(status="FAILED", retry_id="next")
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), t["task_id"]))
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        (
            "next",
            "demo",
            json.dumps(
                t | {"task_id": "next", "retry_id": None, "status": "COMPLETED"}
            ),
        ),
    )
    data = periods.read(
        e.cfg, {"demo": periods.scope(e, "demo")}, periods.Selection(**OP)
    )
    [row] = data["projects"]
    assert row == {
        "project": "demo",
        "incomplete": True,
        "groups": [],
        "background": [],
    }


def test_mixed_models_hide_price_and_do_not_create_bounds():
    t = job(1)
    t["attempts"][0].update(request_count=2, request_model="MIXED")
    g = rows(t)["groups"][0]
    [part] = g["previous"]["components"]
    assert "model" in g["gaps"] and part["tokens"] == 50
    assert part["per_accepted"] is part["upper"] is part["lower"] is None


@run
async def test_busy_reader_rejects_overlap_and_releases_after_failure(e):
    e.daemon = True
    seed(e, "demo", 1, 100)
    started, release = asyncio.Event(), asyncio.Event()

    async def stalled(*args):
        started.set()
        await release.wait()
        raise ValueError("private")

    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        with patch.object(periods.monitor_history, "offload", side_effect=stalled):
            first = asyncio.create_task(c.post(URL, json=OP))
            try:
                await asyncio.wait_for(started.wait(), 5)
                assert (await c.post(URL, json=OP)).status_code == 429
            finally:
                release.set()
            failed = await first
            assert failed.status_code == 409 and "private" not in failed.text
        with patch.object(periods, "MAX_BYTES", 128):
            assert (await c.post(URL, json=OP)).status_code == 409
        assert (await c.post(URL, json=OP)).status_code == 200


def test_cross_revision_retry_is_not_proof_of_acceptance():
    a, b = job(1), job(2)
    a.update(status="FAILED", retry_id=b["task_id"])
    b.update(base_revision="d" * 40)
    prev = rows(a, b)["groups"][0]["previous"]
    assert prev["unjudged"] == 1 and prev["accepted"] == prev["covered"] == 0


def shifted_jobs():
    # The new period has more expensive assignments. Both unit costs fell.
    jobs = []
    for at, easy, cheap_cost, hard_cost in ((10, 40, 50, 200), (100, 20, 40, 180)):
        for i in range(60):
            item = job(10000 + len(jobs), at, cheap_cost if i < easy else hard_cost)
            if i >= easy:
                item["paths"].append("another-private-file")
            jobs.append(item)
    return jobs


def test_standardized_mix_reverses_misleading_raw_trend():
    jobs = shifted_jobs()
    report = rows(*jobs)
    assert rows(*reversed(jobs)) == report
    [group] = report["groups"]
    assert group["gaps"] == ["mix"] and not group["deltas"]
    assert group["current"]["components"][0]["per_accepted"] == pytest.approx(8000 / 60)
    fixed = group["fixed_mix"]
    assert fixed["status"] == "ESTIMATE" and fixed["strata"] == 2
    assert fixed["previous_acceptance"] == fixed["estimated_acceptance"] == 1
    [part] = fixed["components"]
    assert part["previous"] == 100
    assert part["estimate"] == pytest.approx(5200 / 60)
    assert part["change"] == pytest.approx(-800 / 60)
    assert part["contributions"] == pytest.approx(
        {
            "initial": -800 / 60,
            "repeat": 0,
            "review": 0,
            "diagnostic": 0,
            "acceptance": 0,
        }
    )
    assert "private" not in json.dumps(report)
    assert "signature" not in json.dumps(report)


def test_weighted_denominator_includes_failures_retries_and_reviews():
    jobs = shifted_jobs()
    for item in jobs[60:70]:
        item["status"] = "FAILED"
        item["attempts"][0]["failed"] = True
    # Charge all work, even an unsuccessful first attempt, to the initial cell.
    first = jobs[60]
    retry = job(301, 120, 75)
    first["retry_id"] = retry["task_id"]
    # One linked review in each period, even beyond the measurement cutoff.
    jobs.extend(
        [
            retry,
            review(retry, "next", 35) | {"created": 202},
            review(jobs[0], "last", 25) | {"created": 40},
        ]
    )
    [group] = rows(*jobs)["groups"]
    fixed = group["fixed_mix"]
    assert fixed["estimated_acceptance"] == pytest.approx((11 * 2 + 40 * 0.5) / 60)
    [part] = fixed["components"]
    assert part["previous"] == pytest.approx(6025 / 60)
    assert part["estimate"] == pytest.approx((5200 + 2 * (75 + 35)) / 42)
    multiplier = (1 + 60 / 42) / 2
    assert part["contributions"] == pytest.approx(
        {
            "initial": (-800 / 60) * multiplier,
            "repeat": (150 / 60) * multiplier,
            "review": (45 / 60) * multiplier,
            "diagnostic": 0,
            "acceptance": (60 / 42 - 1) * (6025 + 5420) / 120,
        }
    )
    assert sum(part["contributions"].values()) == pytest.approx(part["change"])
    jobs[-1]["attempts"][0]["usage_incomplete"] = True
    assert "fixed_mix" not in rows(*jobs)["groups"][0]


def test_components_never_pool_token_units():
    jobs = shifted_jobs()
    for i, item in enumerate(jobs):
        if len(item["paths"]) == 2:
            item["attempts"] = [
                attempt("kimi", 200 if i < 60 else 180, item["created"] + 1)
            ]
            item["owner"] = item["provider"] = "kimi"
            item["operator_rating"]["stamp"] = supervision.stamp(item)
    fixed = rows(*jobs)["groups"][0]["fixed_mix"]
    a, b = fixed["components"]
    assert a["provider"] == "codex" and b["provider"] == "kimi"
    assert a["change"] == pytest.approx(-400 / 60)
    assert b["change"] == pytest.approx(-400 / 60)


def test_fixed_mix_never_drops_unmatched_cells_or_missing_records():
    jobs = shifted_jobs()

    def result():
        return rows(*jobs)["groups"][0]

    jobs[-1]["risk"] = "critical"
    assert result()["fixed_mix"] == {"status": "DIFFERENT_ASSIGNMENTS"}
    jobs[-1]["risk"] = "normal"
    jobs[60]["paths"].append("third")
    assert result()["fixed_mix"] == {"status": "SPARSE"}
    jobs[60]["paths"].pop()
    for item in jobs[60:78]:
        item["status"] = "FAILED"
    assert result()["fixed_mix"] == {"status": "SPARSE"}
    for item in jobs[60:78]:
        item["status"] = "COMPLETED"
    for status in ("RUNNING", "WAITING_FOR_PROVIDER"):
        jobs[-1]["status"] = status
        assert "fixed_mix" not in result()
    jobs[-1]["status"] = "COMPLETED"
    del jobs[-1]["operator_rating"]
    assert "fixed_mix" not in result()
    g = periods.project_rows("demo", shifted_jobs(), {}, 10, 100, 200, incomplete=True)[
        "groups"
    ][0]
    assert "ledger" in g["gaps"] and "fixed_mix" not in g


@pytest.mark.parametrize("changed_share", [False, True])
def test_review_environment_swap_between_strata_blocks_prices(changed_share):
    jobs = shifted_jobs()
    if not changed_share:
        for t in jobs[80:100]:
            t["paths"].pop()
    for i, index in enumerate((0, 40, 60, 100)):
        check = review(jobs[index], "rev" + str(index), 20) | {"created": 150}
        check["attempts"][0]["execution_env"]["signature"] = (
            "1" if i in (0, 3) else "2"
        ) * 64
        jobs.append(check)
    group = rows(*jobs)["groups"][0]
    assert group["gaps"] == ["mix"] and not group["deltas"]
    assert group["fixed_mix"] == {"status": "DIFFERENT_ENVIRONMENTS"}


@pytest.mark.parametrize("new_count", [1, 19])
def test_review_runtime_shares_use_exact_ratios(new_count):
    jobs = shifted_jobs()
    for start, n, maximum in ((0, 2, 40), (60, new_count, 20)):
        for idx in range(maximum):
            check = review(
                jobs[start + idx], f"checked{start + idx}", 500 if idx < n else 50
            ) | {"created": 160}
            check["attempts"][0]["execution_env"]["signature"] = (
                "1" if idx < n else "2"
            ) * 64
            jobs.append(check)
    [g] = rows(*jobs)["groups"]
    if new_count == 1:
        # Same fractions 2/40 and 1/20. Changed review counts are expected.
        assert g["fixed_mix"]["components"][0]["change"] == pytest.approx(-800 / 60)
    else:
        assert g["fixed_mix"] == {"status": "DIFFERENT_ENVIRONMENTS"}
    assert not g["deltas"]


def test_diagnostics_without_runtime_stay_in_totals_only():
    jobs = shifted_jobs()
    receipt = periods.lab_lifecycle.Spend("p100", "diagnostic", 90, True, False)
    ledger = {jobs[i]["task_id"]: [(None, receipt)] for i in (0, 60)}
    group = periods.project_rows("demo", jobs, {}, 10, 100, 200, diagnostics=ledger)[
        "groups"
    ][0]
    assert group["fixed_mix"] == {"status": "UNVERIFIED_DIAGNOSTIC"}
    assert group["current"]["components"][-1]["tokens"] == 90


def test_changing_acceptance_and_workload_are_separate_and_reversible():
    # Identical spend per submitted task. Twice as many submissions, half
    # accepted. Failed objectives are charged, never added a second time.
    jobs = [job(i, 10 if i < 20 else 100, 90) for i in range(60)]
    for item in jobs[40:]:
        item["status"] = "FAILED"
        item["attempts"][0]["failed"] = True
    [delta] = rows(*jobs)["groups"][0]["deltas"]
    assert delta["change"] == 90
    assert delta["contributions"] == {
        "initial": 0,
        "repeat": 0,
        "review": 0,
        "diagnostic": 0,
        "acceptance": 90,
    }
    for item in jobs:
        item["created"] = 110 - item["created"]
        item["attempts"][0].update(at=item["created"] + 1, end=item["created"] + 3)
        item["operator_rating"]["at"] = item["created"] + 4
    [reverse] = rows(*jobs)["groups"][0]["deltas"]
    assert reverse["contributions"] == {
        k: -v for k, v in delta["contributions"].items()
    }


def test_attempt_boundaries_and_failed_review_are_charged_once():
    jobs = [job(i, 10 if i < 20 else 100, 100 if i < 20 else 80) for i in range(40)]
    old = review(jobs[0], "old", 30) | {"created": 15}
    new = review(jobs[20], "new", 60) | {"created": 110}
    new["attempts"][0]["failed"] = True
    new["attempts"].append(attempt("codex", 90, 115))
    jobs[20]["attempts"][0]["failed"] = True
    jobs[20]["attempts"].append(attempt("codex", 280, 105))
    jobs[20]["operator_rating"].update(at=109, stamp=supervision.stamp(jobs[20]))
    # No net change: cheaper first attempts offset additional work and review.
    group = rows(*jobs, old, new)["groups"][0]
    [delta] = group["deltas"]
    assert delta["contributions"] == {
        "initial": -20,
        "repeat": 14,
        "review": 6,
        "diagnostic": 0,
        "acceptance": 0,
    }
    assert delta["change"] == 0
    new["attempts"][0]["usage_incomplete"] = True
    assert "contributions" not in json.dumps(rows(*jobs, old, new))


def test_takeover_is_repeat_for_actual_provider_only():
    jobs = [job(i, 10 if i < 20 else 100, 90, "kimi") for i in range(40)]
    for idx, amount in ((0, 20), (20, 100)):
        item = jobs[idx]
        item["owner"] = "codex"
        item["attempts"][0]["failed"] = True
        item["attempts"].append(attempt("codex", amount, item["created"] + 5))
        item["operator_rating"].update(
            at=item["created"] + 8, stamp=supervision.stamp(item)
        )
    codex, kimi = rows(*jobs)["groups"][0]["deltas"]
    assert codex["provider"] == "codex"
    assert codex["contributions"]["repeat"] == codex["change"] == 4
    assert kimi["provider"] == "kimi" and not any(kimi["contributions"].values())


def test_direct_comparison_keeps_precision_and_symmetry_with_unequal_sample_sizes():
    # Subtracting rounded per-outcome floats at this scale distorts the
    # one-token increase across 40 trials.
    cost = 900_000_000_000
    items = [job(i, 10 if i < 20 else 100, cost + int(i == 59)) for i in range(60)]
    [delta] = rows(*items)["groups"][0]["deltas"]
    assert delta["change"] == delta["contributions"]["initial"] == 1 / 40
    assert sum(delta["contributions"].values()) == delta["change"]


def test_equal_mix_multiple_different_effects_reverse_sign():
    items = [job(i, 10 if i < 20 else 100, 110 if i < 20 else 60) for i in range(40)]
    for item in items[20:25]:
        item["status"] = "FAILED"
        item["attempts"][0]["failed"] = True
    [forward] = rows(*items)["groups"][0]["deltas"]
    assert forward["change"] == -30
    assert forward["contributions"]["initial"] == pytest.approx(-50 * 7 / 6)
    assert forward["contributions"]["acceptance"] == pytest.approx(85 / 3)
    for item in items:
        item["created"] = 110 - item["created"]
        item["attempts"][0].update(at=item["created"] + 1, end=item["created"] + 3)
        item["operator_rating"]["at"] = item["created"] + 4
    [backward] = rows(*items)["groups"][0]["deltas"]
    assert backward["contributions"] == {
        k: -v for k, v in forward["contributions"].items()
    }


def test_one_missing_provider_does_not_conceal_other_complete_counters():
    jobs = [job(i, 10 if i < 21 else 100, 90) for i in range(42)]
    for item in (jobs[0], jobs[-1]):
        item["attempts"][0]["failed"] = True
        item["attempts"].append(
            attempt("kimi", None, item["created"] + 5) | {"failed": True}
        )
        item.update(status="FAILED", owner="kimi")
    [group] = rows(*jobs)["groups"]
    assert group["gaps"] == ["usage"] and not group["deltas"]
    for side in (group["previous"], group["current"]):
        assert side["eligibility"] == {"ready": 20, "gaps": {"usage": 1}}
        codex, kimi = side["components"]
        assert codex["provider"] == "codex" and codex["per_accepted"] is None
        assert codex["model_only_per_accepted"] == 21 * 90 / 20
        assert "model_only_per_accepted" not in kimi
    for edit in ({"owner": "unassigned", "status": "RUNNING"}, {"owner": "other"}):
        result = rows(*(jobs[:-1] + [jobs[-1] | edit]))["groups"][0]
        assert "model_only_per_accepted" not in json.dumps(result["current"])


def test_missing_environment_and_scope_are_not_complete_for_comparison():
    item = job(5)
    item["attempts"][0].pop("execution_env")
    item["attempts"][0].pop("profile_version")
    side = rows(item, job(6))["groups"][0]["previous"]
    assert side["covered"] == 2
    assert side["eligibility"] == {"ready": 1, "gaps": {"environment": 1, "scope": 1}}
    item["attempts"][0].pop("transport_usage")
    item["attempts"].append(attempt("codex", None, 20))
    assert rows(item)["groups"][0]["previous"]["eligibility"]["gaps"]["usage"] == 1


@pytest.mark.parametrize(
    ("extra", "expected"), [(0, "SAME_SIGN"), (180, "CAN_VANISH"), (240, "CAN_REVERSE")]
)
def test_one_objective_sensitivity_includes_linked_reviews(extra, expected):
    jobs = [job(i, 10 if i < 21 else 100, 100 if i < 21 else 90) for i in range(42)]
    jobs.extend(
        [
            review(jobs[0], "old", 30) | {"created": 50},
            review(jobs[-1], "new", 30 + extra) | {"created": 220},
        ]
    )
    [delta] = rows(*jobs)["groups"][0]["deltas"]
    assert delta["sensitivity"] == expected
    assert isinstance(delta["sensitivity"], str)


def test_scope_and_minimum_for_sensitivity():
    jobs = [job(i, 10 if i < 20 else 100, 100) for i in range(40)]
    assert rows(*jobs)["groups"][0]["deltas"][0]["sensitivity"] == "MINIMUM"
    jobs.extend([job(50), job(51, 100)])
    assert rows(*jobs)["groups"][0]["deltas"][0]["sensitivity"] == "ZERO_CAN_MOVE"
    for item in jobs[20:37]:
        item["status"] = "FAILED"
    jobs[37]["status"] = "FAILED"
    assert rows(*jobs)["groups"][0]["deltas"][0]["sensitivity"] == "MINIMUM"


def test_weighted_direction_against_full_recalculation():
    # The previous mix changes too when removing an older objective.
    from fractions import Fraction
    from random import Random

    def recalculate(data):
        old, new = data
        total_old = sum(x for cell in old for x, y in cell)
        success_old = sum(y for cell in old for x, y in cell)
        total_new = success_new = Fraction()
        for earlier, later in zip(old, new, strict=True):
            weight = Fraction(len(earlier), len(later))
            total_new += weight * sum(x for x, y in later)
            success_new += weight * sum(y for x, y in later)
        return total_new / success_new - Fraction(total_old, success_old)

    rng = Random(195)
    seen = set()
    for trial in range(24):
        data = []
        jobs = []
        for at, counts in ((10, (21, 23)), (100, (26, 21))):
            data.append([])
            for group, count in enumerate(counts):
                cell = []
                data[-1].append(cell)
                for pos in range(count):
                    cost = rng.randint(10, 250)
                    ok = pos < 4 or rng.random() < 0.7
                    if pos == 0 and trial % 4 == 0:
                        cost = 950
                    cell.append((cost, ok))
                    entry = job(40000 + len(jobs), at, cost)
                    if group:
                        entry["paths"].append("extra")
                    if not ok:
                        entry["status"] = "FAILED"
                    jobs.append(entry)
        delta = recalculate(data)
        values = []
        for side in data:
            for cell in side:
                for pos in range(len(cell)):
                    removed = cell.pop(pos)
                    values.append(recalculate(data))
                    cell.insert(pos, removed)
        expected = "SAME_SIGN"
        if delta == 0:
            expected = "ZERO_CAN_MOVE" if any(values) else "ZERO"
        elif any(v * delta < 0 for v in values):
            expected = "CAN_REVERSE"
        elif 0 in values:
            expected = "CAN_VANISH"
        [part] = rows(*jobs)["groups"][0]["fixed_mix"]["components"]
        assert part["change"] == float(delta)
        assert part["sensitivity"] == expected
        seen.add(expected)
    assert {"SAME_SIGN", "CAN_REVERSE"} <= seen


def test_zero_spend_on_other_provider_and_retry_consolidation():
    jobs = [job(i, 10 if i < 21 else 100, 90) for i in range(42)]
    assert rows(*jobs)["groups"][0]["deltas"][0]["sensitivity"] == "ZERO"
    # Two equal large retry costs, each linked to the same original objective.
    # Dropping just one attempt would not eliminate the entire delta.
    jobs[-1].update(status="FAILED", retry_id=f"{76:032x}")
    jobs.extend(
        [
            job(76, 120, 100) | {"status": "FAILED", "retry_id": f"{77:032x}"},
            job(77, 150, 100),
        ]
    )
    [delta] = rows(*jobs)["groups"][0]["deltas"]
    assert delta["sensitivity"] == "CAN_VANISH"
    # The first model has no cost in the Kimi-only submissions. It must still
    # include their acceptance in the denominator when removing one objective.
    mix = [
        job(i, 10 if i < 21 else 100, 90, "kimi" if i % 21 == 0 else "codex")
        for i in range(42)
    ]
    codex, kimi = rows(*mix)["groups"][0]["deltas"]
    assert codex["sensitivity"] == kimi["sensitivity"] == "ZERO_CAN_MOVE"


def benchmark():
    """Manual fixture only. Two 500 + 500 cohorts and two out-of-window seed rows."""
    if os.environ.get("TEST_ISOLATION") != "1":
        raise SystemExit("TEST_ISOLATION=1 required")
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        e.daemon = True
        ids = ["demo", "second"]
        op = periods.Selection(**(OP | {"projects": ids, "lag": 7}))
        at = int(time.time()) // DAY * DAY
        for i, pid in enumerate(ids):
            sample = seed(e, pid, 2001 + i, 100)
            fields = {
                k: sample[k]
                for k in ("project", "root", "history_binding", "history_policy")
            }
            batch = []
            for n in range(1000):
                t = (
                    job(
                        n + 1000 * i,
                        at - DAY * (40 if n < 500 else 10),
                        100 if n < 500 else 80,
                    )
                    | fields
                )
                batch.append((t["task_id"], pid, json.dumps(t)))
            e.db.executemany("INSERT INTO jobs VALUES(?,?,?)", batch)
        times = []
        cpu = time.process_time()
        for _ in range(7):
            start = time.perf_counter()
            pins = {pid: periods.scope(e, pid) for pid in ids}
            report = periods.read(e.cfg, pins, op)
            assert pins == {pid: periods.scope(e, pid) for pid in ids}
            times.append(round((time.perf_counter() - start) * 1000, 1))
            for r in report["projects"]:
                [g] = r["groups"]
                assert (
                    g["previous"]["accepted"] == g["current"]["accepted"] == 500
                    and g["deltas"][0]["change"] == -20
                )
        print(
            "ms",
            times,
            "median",
            statistics.median(times),
            "meanCPUms",
            round((time.process_time() - cpu) * 1000 / 7, 1),
            "process_peak_kib",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        e.db.close()


if __name__ == "__main__":
    benchmark()

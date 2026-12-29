import json
import math

import pytest
from pydantic import ValidationError

from worker import lab_metrics, supervision

from .test_system import e as e  # noqa: PLC0414

RESULT = "1" * 64
BASE = "2" * 40


def task(e, number, **fields):
    worker = "kimi" if number % 2 else "codex"
    record = {
        "task_id": f"{number:032x}",
        "project": "demo",
        "root": str(e.cwd),
        "status": "APPLIED",
        "kind": "task",
        "phase": "task",
        "branch": "main",
        "base_revision": BASE,
        "category": "routine_implementation",
        "complexity": "small",
        "owner": worker,
        "authors": [worker],
        "created": 10,
        "approval": RESULT,
        "result_revision": RESULT,
        "tested": RESULT,
        "commit": "3" * 40,
        "tests": [{"exit": 0, "at": 19, "revision": RESULT}],
        "decision": {
            "task": f"{number:032x}",
            "authors": [worker],
            "reviewer": "human",
            "at": 24,
            "test_at": 19,
            "result": RESULT,
            "branch": "main",
            "base": BASE,
        },
        "attempts": [
            {
                "provider": worker,
                "model": "fixture",
                "at": 12,
                "end": 18,
                "failed": False,
                "input_bytes": 100,
                "transport_usage": {
                    "input_tokens": 40,
                    "cached_input_tokens": 30,
                    "output_tokens": 10,
                },
            }
        ],
        "history": [[12, "RUNNING", ""], [18, "REVIEW_PENDING", ""]],
        **fields,
    }
    return record


def put(e, *tasks):
    e.register(e.cwd, "demo")
    e.db.executemany(
        "INSERT INTO jobs VALUES(?,?,?)",
        ((t["task_id"], t["project"], json.dumps(t)) for t in tasks),
    )


def test_attempt_totals_keep_failover_cost_and_verified_acceptance(e):
    interrupted = {
        "provider": "codex",
        "model": "first",
        "at": 11,
        "end": 12,
        "failed": True,
        "reason": "timeout",
        "transport_usage": {"input_tokens": 11},
    }
    retried = task(e, 1, iterations=1)
    retried["attempts"].insert(0, interrupted)
    accepted = task(e, 3)
    foreign = task(e, 4, project="foreign")
    moved = task(e, 6, root="/different/root")
    moved["attempts"][0]["model"] = "excluded-model"
    put(e, retried, accepted, foreign, moved)
    codex, kimi = lab_metrics.cohorts(e, "demo")
    assert (codex["provider"], kimi["provider"]) == ("codex", "kimi")
    assert (codex["attempts"], codex["timeout_attempts"], codex["failed_attempts"]) == (
        1,
        1,
        1,
    )
    assert (
        codex["measured_attempts"],
        codex["fully_measured_attempts"],
        codex["known_tokens"],
    ) == (1, 0, 11)
    assert codex["lower"] is codex["upper"] is None
    assert (kimi["tasks"], kimi["accepted"], kimi["first_pass"], kimi["reworked"]) == (
        2,
        2,
        1,
        1,
    )
    assert (kimi["attempts"], kimi["failovers"], kimi["known_tokens"]) == (2, 1, 100)
    assert (kimi["accepted_measured"], kimi["accepted_measured_tokens"]) == (1, 50)
    assert (kimi["seconds"], kimi["acceptance_seconds"], kimi["review_seconds"]) == (
        12,
        28,
        12,
    )
    assert not kimi["sufficient_evidence"] and 0 < kimi["lower"] < kimi["upper"] <= 1
    assert lab_metrics.cohorts(e, "foreign") == []


def test_rejected_unverified_and_different_work_stay_distinct(e):
    self_review = task(e, 1)
    self_review["decision"]["reviewer"] = "kimi"
    wrong_snapshot = task(e, 3)
    wrong_snapshot["tests"][0]["revision"] = "4" * 64
    rejected = task(e, 5, status="REJECTED")
    rollback = task(e, 7, rollback=BASE)
    proposal = task(e, 9, status="PROPOSAL_ACCEPTED")
    background = task(e, 11, order_digest=RESULT, kind="analyze", status="COMPLETED")
    stale = task(e, 13, kind="analyze", phase="analyze", status="COMPLETED")
    stale["operator_rating"] = {"stamp": "5" * 64, "at": 20, "value": 1}
    rated = task(e, 15, kind="analyze", phase="analyze", status="COMPLETED")
    rated["operator_rating"] = {"stamp": supervision.stamp(rated), "at": 25, "value": 1}
    put(
        e,
        self_review,
        wrong_snapshot,
        rejected,
        rollback,
        proposal,
        background,
        stale,
        rated,
    )
    regular, advisor = lab_metrics.cohorts(e, "demo")
    assert (regular["accepted"], regular["outcome_samples"]) == (1, 3)
    assert regular["tasks"] == 7
    assert regular["integrated"] == 3
    assert regular["rejected"] == regular["rollbacks"] == 1
    assert (advisor["tasks"], advisor["accepted"], advisor["known_tokens"]) == (
        1,
        0,
        50,
    )
    assert advisor["background"] is True


def test_incomplete_legacy_and_multiple_attempts_in_same_cohort(e):
    old = task(
        e,
        2,
        status="FAILED",
        category="unknown-category",
        model="/private/model.gguf",
        attempts=[],
        history=[[12, "RUNNING", ""], [16, "RUNNING", ""], [18, "FAILED", ""]],
    )
    current = task(e, 4)
    current["attempts"].append({**current["attempts"][0], "at": 19, "end": 20})
    current["attempts"][-1]["transport_usage"] = {
        "input_tokens": 30,
        "output_tokens": 8,
        "requests": 2,
        "measured_requests": 1,
    }
    put(e, old, current)
    legacy, model = lab_metrics.cohorts(e, "demo")
    assert legacy["model"] == legacy["category"] == "UNKNOWN"
    assert (
        legacy["tasks"],
        legacy["failed"],
        legacy["attempts"],
        legacy["measured_attempts"],
    ) == (1, 1, 2, 0)
    assert (model["tasks"], model["accepted"], model["known_tokens"]) == (1, 1, 88)
    assert model["fully_measured_attempts"] == 1 and model["accepted_measured"] == 0


def test_historical_codex_usage_does_not_duplicate_current_ledger(e):
    historical = task(e, 2)
    historical["attempts"][0].pop("transport_usage")
    current = task(e, 4)
    put(e, historical, current)
    for row in (historical, current):
        e.emit(
            "TURN_COMPLETED",
            row,
            at=19,
            source="codex",
            payload={"input_tokens": 40, "output_tokens": 10},
        )
    e.emit(
        "TURN_COMPLETED",
        historical,
        project="foreign",
        at=20,
        source="codex",
        payload={"input_tokens": 700},
    )
    e.emit(
        "TURN_COMPLETED",
        historical,
        at=19,
        source="codex",
        payload={"input_tokens": 700},
        key="current",
    )
    [result] = lab_metrics.cohorts(e, "demo")
    assert result["known_tokens"] == 100
    assert result["fully_measured_attempts"] == 2


def test_wilson_95_matches_reference():
    assert lab_metrics.wilson(0, 0) == (None, None)
    assert lab_metrics.wilson(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert lab_metrics.wilson(0, 20) == pytest.approx((0.0, 0.16113), abs=1e-5)
    assert lab_metrics.wilson(20, 20) == pytest.approx((0.83887, 1.0), abs=1e-5)


def test_precision_recall_reciprocal_rank_and_discount():
    scores = lab_metrics.ranking_metrics({"1": 3, "2": 1}, ["0", "2", "2", "1"], 3)
    assert scores == pytest.approx(
        {
            "precision_at_k": 1 / 3,
            "recall_at_k": 1 / 2,
            "mrr": 1 / 2,
            "ndcg_at_k": (1 / math.log2(3)) / (7 + 1 / math.log2(3)),
        }
    )
    assert lab_metrics.ranking_metrics({"1": 1}, [], 5) == dict.fromkeys(scores, 0)
    assert lab_metrics.ranking_metrics({"1": 1}, ["1"], 5)["precision_at_k"] == 0.2
    assert lab_metrics.ranking_metrics({"1": 1e-300}, ["1"], 1)["ndcg_at_k"] == 1
    for relevance in ({"1": math.nan}, {"1": -1}, {"1": 0}, {"1": 10**400}, {}):
        with pytest.raises(ValueError):
            lab_metrics.ranking_metrics(relevance, [], 5)


def payload():
    return {
        "version": 1,
        "revision": BASE,
        "provenance": {
            "origin": "user_provided",
            "judgment": "human",
            "license": "0",
            "rights_verified": True,
            "consent": True,
            "purpose": "evaluation",
            "source_sha256": "0" * 64,
        },
        "baseline": {"id": "0", "config_sha256": "1" * 64},
        "candidate": {"id": "1", "config_sha256": "2" * 64},
        "cases": [
            {
                "id": "0",
                "relevance": {"1": 3, "2": 0},
                "baseline": {"ids": ["2"], "latency_ms": 8},
                "candidate": {"ids": ["1"], "latency_ms": 6},
            },
            {
                "id": "1",
                "relevance": {"1": 2},
                "baseline": {"ids": ["1", "1"], "latency_ms": 10},
                "candidate": {"ids": ["1", "3"]},
            },
        ],
    }


def test_paired_evaluation_and_reproducibility(tmp_path, capsys):
    file = tmp_path / "input.json"
    file.write_text(json.dumps(payload()))
    assert lab_metrics.main([str(file), "--k", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == lab_metrics.evaluate(lab_metrics.read_evaluation(file), 2)
    assert report["paired_delta"]["recall_at_k"] == {
        "mean": 0.5,
        "win": 1,
        "loss": 0,
        "tie": 1,
    }
    assert report["baseline"]["duplicate_positions"] == 1
    assert report["candidate"]["judged_positions"] == 2
    measured = report["candidate"]["measurements"]["latency_ms"]
    assert measured == {"samples": 1, "mean": 6, "p50": 6, "p95": 6}
    assert report["candidate"]["measurements"]["npu_ms"]["mean"] is None
    assert report["paired_measurement_delta"]["latency_ms"] == {
        "samples": 1,
        "mean": -2,
        "p50": -2,
        "p95": -2,
    }
    assert "relevance" not in json.dumps(report)
    data = payload()
    data["provenance"]["source_sha256"] = "9" * 64
    altered = lab_metrics.evaluate(lab_metrics.Evaluation.model_validate(data), 2)
    assert altered["evaluation_digest"] != report["evaluation_digest"]


def test_eval_refuses_unverified_and_malformed_inputs(tmp_path, capsys):
    for changes in (
        {"origin": "agent_output"},
        {"consent": False},
        {"consent": 1},
        {"license": "NOASSERTION"},
        {"rights_verified": False},
        {"judgment": "model"},
        {"purpose": "training"},
        {"source_sha256": "0"},
    ):
        data = payload()
        data["provenance"].update(changes)
        with pytest.raises(ValidationError):
            lab_metrics.Evaluation.model_validate(data)
    data = payload()
    data["cases"].append(data["cases"][0])
    with pytest.raises(ValidationError):
        lab_metrics.Evaluation.model_validate(data)
    file = tmp_path / "input.json"
    file.write_text('{"private_string":1,"private_string":2}')
    with pytest.raises(SystemExit) as exc:
        lab_metrics.main([str(file)])
    assert exc.value.code == 2
    assert "private_string" not in capsys.readouterr().err
    link = tmp_path / "link.json"
    link.symlink_to(file)
    with pytest.raises(OSError):
        lab_metrics.read_evaluation(link)


def workflows(e):
    from worker.lab_lifecycle import Workflows

    result = Workflows()
    rows = lab_metrics.cohorts(e, "demo", workflows=result)
    return rows, result.result()


def test_missing_attempt_and_takeover_with_same_owner_do_not_count_as_full(e):
    incomplete = task(e, 2, iterations=1)
    incomplete["history"].insert(0, [10, "RUNNING", ""])
    takeover = task(e, 4)
    takeover["history"].append([20, "CHANGES_REQUESTED", "Codex takeover"])
    malformed = task(e, 6)
    malformed["attempts"].insert(0, {"provider": "bad id"})
    put(e, incomplete, takeover, malformed)
    [model], [group] = workflows(e)
    assert (model["accepted"], model["accepted_measured"], model["known_tokens"]) == (
        3,
        0,
        150,
    )
    assert group["covered"] == 0 and group["accepted"] == 3


def test_rework_and_failure_cost_per_delivery(e):
    reworked = task(e, 2, iterations=1)
    first = {
        **reworked["attempts"][0],
        "at": 10,
        "end": 11,
        "failed": True,
        "transport_usage": {"input_tokens": 23, "output_tokens": 7},
    }
    reworked["attempts"].insert(0, first)
    reworked["history"].insert(0, [10.1, "RUNNING", ""])
    failed = task(e, 4, status="FAILED")
    failed["attempts"][0]["failed"] = True
    put(e, reworked, failed, task(e, 6, status="RUNNING"), task(e, 8, root="/other"))
    [row], [group] = workflows(e)
    assert (row["accepted_measured"], row["accepted_measured_tokens"]) == (1, 80)
    assert (group["closed"], group["covered"], group["accepted"]) == (2, 2, 1)
    [cost] = group["components"]
    assert cost["tokens"] == 130 and cost["failed_tokens"] == 80
    assert cost["attempts"] == cost["complete"] == 3


def test_failover_linked_review_is_spend_never_acceptance(e):
    result = task(e, 2)
    result["attempts"].insert(
        0, {**task(e, 1)["attempts"][0], "at": 10, "end": 11, "failed": True}
    )
    result["authors"] = result["decision"]["authors"] = ["codex", "kimi"]
    link = {
        "source": result["task_id"],
        "digest": "f" * 64,
        "base": BASE,
        "branch": "main",
    }

    def review(i, **fields):
        return task(
            e,
            i,
            kind="analyze",
            role="code_reviewer",
            status="COMPLETED",
            advisory=link | fields,
        )

    put(
        e,
        result,
        review(4),
        review(6, base="a" * 40),
        review(8, source="other"),
        task(e, 10, order_digest=RESULT, kind="analyze", status="COMPLETED"),
    )
    rows, [group] = workflows(e)
    assert not sum(r["accepted"] for r in rows)
    assert (
        group["closed"]
        == group["covered"]
        == group["accepted"]
        == group["switched"]
        == 1
    )
    codex, kimi = group["components"]
    assert codex["tokens"] == 150 and codex["review_tokens"] == 100
    assert kimi["tokens"] == kimi["failed_tokens"] == 50
    assert RESULT not in json.dumps(group)
    assert workflows(e)[1] == [group]


def test_empty_review_and_unverified_approval_do_not_inflate_evidence(e):
    source = task(e, 2)
    link = {
        "source": source["task_id"],
        "digest": RESULT,
        "base": BASE,
        "branch": "main",
    }
    advisory = task(
        e, 4, kind="analyze", status="CANCELLED", advisory=link, attempts=[], history=[]
    )
    invalid = task(e, 6, approval="5" * 64)
    put(e, source, advisory, invalid, task(e, 8, rollback=BASE))
    _, [group] = workflows(e)
    assert (group["closed"], group["accepted"], group["covered"]) == (2, 1, 1)


@pytest.mark.parametrize(
    "requests,reported",
    [(0, 0), (True, True), (2, 2), (1, True), (-1, -1), (None, None)],
)
def test_ambiguous_request_coverage(requests, reported):
    raw = {
        "requests": requests,
        "measured_requests": reported,
        "input_tokens": 40,
        "output_tokens": 0,
    }
    assert lab_metrics.measurement({"transport_usage": raw}) == (40, False)


def test_unowned_failure_can_be_measured_but_pending_review_cannot(e):
    failed = task(e, 2, owner="unassigned", status="FAILED")
    failed["attempts"][0]["failed"] = True
    source = task(e, 4)
    review = task(
        e,
        6,
        kind="analyze",
        owner="unassigned",
        status="QUEUED",
        attempts=[],
        history=[],
        advisory={
            "source": source["task_id"],
            "base": BASE,
            "branch": "main",
            "digest": RESULT,
        },
    )
    put(e, failed, source, review)
    _, [group] = workflows(e)
    assert (group["closed"], group["covered"], group["accepted"]) == (2, 1, 1)
    assert group["components"][0]["failed_tokens"] == 50
    e.db.execute("DELETE FROM jobs WHERE id=?", (review["task_id"],))
    assert workflows(e)[1][0]["covered"] == 2


def test_rejected_read_in_denominator_and_client_edits_are_not_metered(e):
    reads = []
    for i, rating in enumerate([1, -1, None], start=1):
        read = task(e, 2 * i, kind="analyze", phase="analyze", status="COMPLETED")
        if rating:
            read["operator_rating"] = {
                "stamp": supervision.stamp(read),
                "value": rating,
                "at": 30,
            }
        reads.append(read)
    put(e, *reads, task(e, 8, client_edit=True))
    _, [analyze, edit] = workflows(e)
    assert (analyze["closed"], analyze["accepted"], analyze["covered"]) == (2, 1, 2)
    assert analyze["components"][0]["tokens"] == 100
    assert (edit["closed"], edit["accepted"], edit["covered"]) == (1, 1, 0)


def test_overlapping_attempts_never_report_complete(e):
    result = task(e, 2)
    result["attempts"].append({**result["attempts"][0], "at": 17, "end": 19})
    put(e, result)
    [model], [group] = workflows(e)
    assert model["accepted_measured"] == group["covered"] == 0


def sample_environment():
    return {
        "schema": 1,
        "signature": "e" * 64,
        "access": "WORKSPACE",
        "commands": 60,
        "timeout_seconds": 120,
        "memory_mb": 512,
        "cpu_percent": 100,
        "pinned": False,
    }


def rag_sample(e):
    jobs = []
    for i, cost in enumerate((100, 100, 100, 60, 60, 60, 180)):
        t = task(e, 2 * i + 2, role="developer", risk="normal", mode="BALANCED")
        a = t["attempts"][0]
        a.update(
            assigned_base=BASE,
            environment_schema=1,
            execution_env=sample_environment(),
            profile_version=1,
            rag_assigned=i >= 3,
            rag={"mode": "TEXT" if i >= 3 else "DISABLED", "selected": int(i >= 3)},
            transport_usage={"input_tokens": cost - 10, "output_tokens": 10},
        )
        if i == 6:
            t.update(status="FAILED", owner="unassigned")
            a["failed"] = True
            a.pop("rag")
        jobs.append(t)
    return jobs


def rag_costs(e):
    from worker.lab_lifecycle import Workflows

    w = Workflows()
    lab_metrics.cohorts(e, "demo", workflows=w)
    w.result()
    return w.rag_report()


def test_rag_failure_reverses_apparent_savings(e):
    jobs = rag_sample(e)
    jobs[3]["attempts"][0]["rag"] = {"mode": "EMPTY", "selected": 0}
    put(e, *jobs, task(e, 18, root="/other"))
    report = rag_costs(e)
    assert report["eligible"] == 7 and report["unassigned"] == 0
    [group] = report["pairs"]
    assert group["enabled"] == {"closed": 4, "accepted": 3, "with_hints": 2}
    assert group["disabled"] == {"closed": 3, "accepted": 3, "with_hints": 0}
    [row] = group["components"]
    assert (row["disabled"], row["enabled"]) == (300, 360)
    assert (row["enabled"] - row["disabled"]) / 3 == 20
    assert BASE not in json.dumps(report) and "main" not in json.dumps(report)


@pytest.mark.parametrize(
    "reason",
    [
        "partial",
        "mismatched_model",
        "missing",
        "profile",
        "root",
        "unknown",
        "switch",
        "pending_review",
        "small",
    ],
)
def test_rag_unmatched_or_incomplete(e, reason):
    jobs = rag_sample(e)
    last = jobs[-1]["attempts"][0]
    if reason == "partial":
        last["usage_incomplete"] = True
    elif reason == "mismatched_model":
        last.update(assigned_model="fixture", model="renamed")
    elif reason == "missing":
        jobs[3]["attempts"][0].pop("rag_assigned")
    elif reason == "profile":
        jobs[3]["attempts"][0]["profile_version"] = 2
    elif reason == "root":
        jobs[3]["root"] = "/other"
    elif reason == "unknown":
        jobs[4]["attempts"][0]["model"] = "UNKNOWN"
    elif reason == "switch":
        jobs[3]["attempts"][0]["rag_assigned"] = False
    elif reason == "pending_review":
        jobs.append(
            task(
                e,
                40,
                status="RUNNING",
                kind="analyze",
                advisory={
                    "source": jobs[4]["task_id"],
                    "branch": "main",
                    "digest": RESULT,
                },
            )
        )
    else:
        jobs.pop(3)
    put(e, *jobs)
    report = rag_costs(e)
    assert report["pairs"] == []
    if reason == "partial":
        assert report["gaps"]["missing_usage"] == 1
    if reason == "unknown":
        assert report["gaps"]["unknown_model"] == 1


def test_rag_separate_components_on_failover_and_review(e):
    jobs = rag_sample(e)
    t = jobs[3]
    first = t["attempts"][0]
    t["attempts"].append(
        {**first, "at": 19, "end": 20, "provider": "kimi", "model": "second"}
    )
    first["failed"] = True
    t.update(owner="kimi", authors=["kimi"])
    t["decision"]["authors"] = ["kimi"]
    review = task(
        e,
        40,
        kind="analyze",
        status="COMPLETED",
        advisory={"source": t["task_id"], "branch": "main", "digest": RESULT},
    )
    put(e, review, *jobs)
    [pair] = rag_costs(e)["pairs"]
    codex, kimi = pair["components"]
    assert codex["provider"] == "codex" and codex["enabled"] == 410
    assert kimi["provider"] == "kimi" and (kimi["enabled"], kimi["disabled"]) == (60, 0)
    assert pair["enabled"]["accepted"] == 3


def test_rag_busy_keeps_text_fallback(e):
    jobs = rag_sample(e)
    jobs[3]["attempts"][0]["rag"]["mode"] = "BUSY"
    put(e, *jobs)
    assert len(rag_costs(e)["pairs"]) == 1


def test_rag_rebased_cost_blocks_original_group(e):
    jobs = rag_sample(e)
    jobs[-1]["base_revision"] = "a" * 40
    put(e, *jobs)
    report = rag_costs(e)
    assert report["pairs"] == [] and report["incomplete"] == 1


def test_rag_unjudged_read_cannot_disappear_from_comparison(e):
    jobs = rag_sample(e)
    for i, t in enumerate(jobs):
        t.update(kind="analyze", phase="analyze", status="COMPLETED", owner="codex")
        if i < 6:
            t["operator_rating"] = {"stamp": supervision.stamp(t), "value": 1, "at": 30}
    jobs[-1]["attempts"][0]["failed"] = False
    put(e, *jobs)
    assert workflows(e)[1][0]["accepted"] == 6
    report = rag_costs(e)
    assert not report["pairs"] and report["incomplete"] == 1
    assert report["gaps"]["unjudged"] == 1

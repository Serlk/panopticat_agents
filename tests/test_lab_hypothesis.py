"""Predeclared trials with disposable arithmetic fixtures only."""

import json
from unittest.mock import patch

import pytest

from worker import lab_backup
from worker import lab_hypothesis as h
from worker import lab_paired as pair
from worker import lab_registry as reg
from worker.store import Store

from .lab_inference_pilot import signed_fixture
from .test_lab_paired import QUALITY_OPTIONS, another, cards, cli
from .test_lab_pilots import holdout, train_reranker
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

quality = h.Criteria(
    hypothesis="quality", min_gain=0.01, min_saved_ms=0, max_p95_ms=100
)
latency = h.Criteria(
    hypothesis="latency", min_gain=0, min_saved_ms=0.001, max_p95_ms=100
)


def test_require_positive_finite_criteria():
    for changes in (
        {"min_gain": 0},
        {"min_saved_ms": 1},
        {"min_gain": float("nan")},
        {"max_p95_ms": 0},
        {"max_p95_ms": float("inf")},
        {"hypothesis": "loss"},
        {"override": True},
    ):
        with pytest.raises(ValueError):
            h.Criteria.model_validate(quality.model_dump() | changes)


@host
@run
async def test_cli_declaration_and_atomic_receipt(e):
    home = e.root.parent
    _, a = await signed_fixture(e, home)
    req = await another(e, a["id"])
    ns = reg.scope(e, "demo")
    before = reg.entries(e, ns, "model")
    options = (*QUALITY_OPTIONS, "--plan-only")
    pre = cli(home, req, *options)
    assert pre.returncode == 0, pre.stderr
    plan = json.loads(pre.stdout)
    assert plan["status"] == "READY" and not cards(e)
    assert cli(home, req, *options).stdout == pre.stdout
    assert cli(home, req, "--max-p95-ms", "10").returncode == 2
    assert cli(home, req, *options, "--min-gain", "0.001").returncode == 2
    with e.lock("slot-0"), pytest.raises(ValueError, match="busy"):
        pair.record(e, "demo", req, quality)
    assert h.load(e, ns, plan["id"])[1]["status"] == "READY"
    output = cli(home, req, *QUALITY_OPTIONS)
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout)
    d = report["decision"]
    assert d["digest"] == plan["digest"] and d["plan"] == plan["id"]
    assert d["declared_at"] == plan["declared_at"] <= report["measured_at"]
    assert d["verdict"] == "NOT_MET" and not d["primary_pass"] and d["rule_pass"]
    assert cards(e) == [report]
    stored, _ = h.load(e, ns, plan["id"])
    base = {
        "accuracy": 0.8,
        "fp": 2,
        "fn": 2,
        "loss": 0.23,
        "brier": 0.08,
        "ece": 0.05,
        "f1": 0.8,
    }
    q = {
        "candidate": base | {"f1": 0.85, "ece": 0.06},
        "incumbent": base,
        "metric": "f1",
        "reason": "incumbent_not_beaten",
        "status": "NOT_IMPROVED",
    }
    rejected = h.decide(stored, q, [{}, {"p95_ms": 1}], {})
    assert rejected.verdict == "NOT_MET" and rejected.regressions == ["ece"]
    with patch.object(pair, "measure", side_effect=AssertionError):
        assert pair.record(e, "demo", req, quality) == report
    with pytest.raises(ValueError, match="conflict"):
        pair.record(e, "demo", req, latency)
    assert reg.entries(e, ns, "model") == before
    assert [
        r[0]
        for r in e.db.execute(
            "SELECT status FROM lab_history WHERE kind=? ORDER BY seq", (h.KIND,)
        )
    ] == ["READY", "STARTED", "RECORDED"]
    assert len(reg.entries(e, ns, pair.KIND)) == 1
    # Existing unplanned exploration cannot acquire a retrospective verdict.
    ordinary = pair.record(e, "demo", req)
    assert "decision" not in ordinary and "decision" not in cards(e)[0]
    reg.path_for(e.root, ns, plan["digest"]).write_bytes(b"bad")
    assert cards(e) == [ordinary]
    with pytest.raises(ValueError):
        pair.record(e, "demo", req, quality)


@host
@run
async def test_abandoned_after_start(e):
    a = await train_reranker(e, serve=False)
    req = await another(e, a, "reference")
    holdout(e, 30)
    ns = reg.scope(e, "demo")
    with (
        patch.object(pair, "measure", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        pair.record(e, "demo", req, latency)
    assert reg.entries(e, ns, h.KIND)[0]["status"] == "STARTED"
    reopened = Store(e.cfg, read_only=True)
    try:
        with patch.object(pair, "measure", side_effect=AssertionError):
            for _ in range(2):
                with pytest.raises(ValueError):
                    pair.record(reopened, "demo", req, latency)
        assert not cards(e) and reg.entries(e, ns, h.KIND)[0]["status"] == "INTERRUPTED"
    finally:
        reopened.db.close()


@host
@run
async def test_restore_and_auxiliary_regressions(e):
    a = await train_reranker(e, serve=False)
    req = await another(e, a, "reference")
    holdout(e, 30)
    ns = reg.scope(e, "demo")
    with patch.object(pair, "measure", side_effect=AssertionError):
        info = pair.record(e, "demo", req, latency, plan_only=True)
    plan, _ = h.load(e, ns, info["id"])
    times = [{}, {"p95_ms": 1}]
    diff = {"ab_delta_ms": -0.002, "ba_delta_ms": -0.003, "median_delta_ms": -0.002}
    scores = {"ndcg_at_5": 0.8, "mrr": 0.9, "recall_at_5": 1.0}
    q = {
        "metric": "ndcg_at_5",
        "status": "NOT_IMPROVED",
        "reason": "incumbent_not_beaten",
        "candidate": scores,
        "incumbent": scores,
    }
    assert h.decide(plan, q, times, diff).verdict == "MET"
    stricter = plan.model_copy(
        update={"criteria": quality.model_copy(update={"min_gain": 0.1})}
    )
    gain = q | {
        "candidate": scores | {"ndcg_at_5": 0.9},
        "status": "PASSED",
        "reason": "passed",
    }
    assert h.decide(stricter, gain, times, diff).verdict == "MET"
    assert h.decide(stricter, q, times, diff).verdict == "NOT_MET"
    assert h.decide(plan, q, times, diff | {"ab_delta_ms": 0.01}).verdict == "NOT_MET"
    assert h.decide(plan, q, [{}, {"p95_ms": 101}], diff).verdict == "NOT_MET"
    assert (
        h.decide(plan, q | {"reason": "baseline_not_beaten"}, times, diff).verdict
        == "NOT_MET"
    )
    regression = h.decide(plan, q | {"candidate": scores | {"mrr": 0.8}}, times, diff)
    assert regression.verdict == "NOT_MET" and regression.regressions == ["mrr"]
    report = pair.record(e, "demo", req, latency)
    assert report["metric"] == "ndcg_at_5" and report["decision"]["plan"] == plan.id
    restored = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(restored.db)
        lab_backup.verify(e, restored.root)
        lab_backup.restrict_restored(e, restored)
        lab_backup.verify(restored)
        assert reg.entries(restored, ns, h.KIND)[0]["status"] == "HISTORICAL"
        assert not pair.public(restored, "demo", ns)
        with pytest.raises(ValueError):
            pair.record(restored, "demo", req, latency)
    finally:
        restored.db.close()


@host
@run
async def test_rollback_after_registration_failure(e):
    _, a = await signed_fixture(e, e.root.parent)
    req = await another(e, a["id"])
    ns = reg.scope(e, "demo")
    with (
        patch.object(h, "verify", side_effect=ValueError("broken link")),
        pytest.raises(ValueError, match="broken link"),
    ):
        pair.record(e, "demo", req, quality)
    assert reg.entries(e, ns, h.KIND)[0]["status"] == "INTERRUPTED"
    assert not reg.entries(e, ns, pair.KIND)
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type='LAB_PAIRED_BENCHMARK'"
    ).fetchone()


@host
@run
async def test_concurrent_completion_between_prepare_and_lock(e):
    from contextlib import contextmanager

    first = await train_reranker(e, serve=False)
    req = await another(e, first, "reference")
    holdout(e, 30)
    pair.record(e, "demo", req, latency, plan_only=True)
    with (
        patch.object(pair, "methodology", return_value="a" * 64),
        pytest.raises(ValueError, match="conflict"),
    ):
        pair.record(e, "demo", req, latency)
    original = Store.lock
    competing = []

    @contextmanager
    def lock(writer, key, shared=False):
        if key == "capacity" and not competing:
            with patch.object(Store, "lock", original):
                competing.append(pair.record(e, "demo", req, latency))
        with original(writer, key, shared):
            yield

    with patch.object(Store, "lock", lock):
        result = pair.record(e, "demo", req, latency)
    assert [result] == competing == cards(e)

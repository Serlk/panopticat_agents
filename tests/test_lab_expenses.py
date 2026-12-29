"""Private, local arithmetic examples. No production agents or source material."""

from unittest.mock import patch

import pytest

from worker import lab_api, lab_expenses, lab_jobs, lab_release
from worker import lab_registry as reg

from .test_lab_jobs import change, queued
from .test_lab_pilots import holdout, train_reranker
from .test_lab_release import assess, classifier_fixture
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def costs(e, key):
    return lab_api.view(e, "demo")["training_costs"][key]


def test_partial_history_and_units():
    history = [
        {"epoch": 1, "seconds": 0.003, "ram_mb": 12},
        {"epoch": 2, "seconds": 0.004, "ram_mb": 11},
    ]
    job = {"epoch": 2, "history": history}
    legacy = lab_expenses.training(job)
    assert legacy["peak_mib"] == 12 and legacy["driver_ms"] == pytest.approx(7)
    assert legacy["host_epochs"] == 0 and legacy["call_ms"] is legacy["prep_ms"] is None
    job["epoch_timing"] = {"2": {"prep_ns": 2000000, "call_ns": 9000000}}
    measured = lab_expenses.training(job)
    assert measured["host_epochs"] == 1
    assert measured["call_ms"] == 9 and measured["prep_ms"] == 2
    history[0].update(seconds=True, ram_mb=float("inf"))
    partial = lab_expenses.training(job)
    assert partial["driver_ms"] == 4 and partial["peak_mib"] == 11
    assert partial["driver_epochs"] == partial["peak_epochs"] == 1
    history[1]["epoch"] = 1
    with pytest.raises(ValueError):
        lab_expenses.training(job)


@host
@run
async def test_resume_and_cancellation(e):
    key, req = queued(e)
    old = lab_jobs.epoch

    async def pause(*args):
        result = await old(*args)
        change(e, key, "pause")
        return result

    with patch.object(lab_jobs, "epoch", side_effect=pause):
        await e.schedule(key)
    one = costs(e, key)
    assert one["epochs"] == one["host_epochs"] == 1
    assert one["call_ms"] >= one["driver_ms"] > 0
    assert one["prep_ms"] > 0 and one["import_ms"] > 0
    change(e, key, "resume")
    await e.schedule(key)
    two = costs(e, key)
    assert two["host_epochs"] == 2 and two["call_ms"] > one["call_ms"]
    assert two["import_ms"] == one["import_ms"]
    assert costs(e, key) == two
    run = lab_jobs.get(e, key)
    assert set(run["epoch_timing"]) == {"1", "2"}
    assert lab_expenses.project(e, "elsewhere", run["scope"], [run], [], [], []) == {}
    assert lab_expenses.project(e, "demo", "0" * 64, [run], [], [], []) == {}
    # Identical request data, different owner action. A cancelled epoch cannot
    # appear in committed training accounting even when the subprocess finished.
    second = lab_jobs.launch(e, "demo", req.model_copy(update={"request_id": "4" * 32}))

    async def cancel(*args):
        result = await old(*args)
        change(e, second, "cancel")
        return result

    with patch.object(lab_jobs, "epoch", side_effect=cancel):
        await e.schedule(second)
    stop = costs(e, second)
    assert stop["call_ms"] is None and stop["epochs"] == 0
    assert stop["import_ms"] == one["import_ms"] and not stop["reports"]


@host
@run
async def test_classifier_plan_and_assessment_share_one_cost(e):
    key, _, request, _ = await classifier_fixture(e)
    report = assess(e, key, "external")
    snapshot = lab_api.view(e, "demo")
    assert snapshot["classifier_trials"][0]["comparison"] == report["id"]
    row = snapshot["training_costs"][key]
    assert len(row["reports"]) == 1 and row["unresolved"] == 0
    sample = row["reports"][0]
    assert sample["candidate"] == 1 and sample["baseline"] == 0
    assert (
        sample["cpu_ms"] == report["cpu_ms"]
        and sample["elapsed_ms"] == report["elapsed_ms"]
    )
    assert sample["peak_bytes"] == report["process_peak_rss_bytes"]
    assert sample["id"] == report["id"] and sample["sandbox_ms"] is None
    assert costs(e, key) == row
    reg.revoke(e, "demo", request.dataset, 1, request.digest)
    revoked = costs(e, key)
    assert revoked["import_ms"] is None and not revoked["reports"]


@host
@run
async def test_multiple_numeric_controls_and_receipt_integrity(e):
    key = await train_reranker(e, serve=False)
    first = holdout(e, 5, "tiny")
    holdout(e, 30)
    for name in ("tiny", "reference", "reference"):
        report = lab_release.evaluate(e, "demo", key, name, 1)
    view = costs(e, key)
    print("numeric pilot", view)
    assert len(view["reports"]) == 2
    assert {x["status"] for x in view["reports"]} == {"INCONCLUSIVE", "PASSED"}
    assert all(x["cpu_ms"] >= 0 and x["elapsed_ms"] >= 0 for x in view["reports"])
    reg.revoke(e, "demo", "tiny", 1, first["digest"])
    assert [r["id"] for r in costs(e, key)["reports"]] == [report["id"]]
    ns = reg.scope(e, "demo")
    reg.path_for(e.root, ns, report["digest"]).write_bytes(b"tampered")
    assert costs(e, key)["reports"] == []


@run
async def test_report_revocation_race(e):
    from worker.store import Store

    from .test_rag_reports import client, pair

    with patch.object(lab_jobs, "can_train", return_value=True):
        key, req = queued(e)
    view = lab_api.view
    writer = Store(e.cfg, existing=True)

    def revoke(*args):
        data = view(*args)
        assert data["training_costs"][key]["import_ms"] > 0
        reg.revoke(writer, "demo", req.dataset, req.version, req.digest)
        return data

    try:
        async with client(e) as c:
            await pair(e, c, "control")
            with patch.object(lab_api, "view", side_effect=revoke):
                response = await c.get("/api/lab/demo")
            assert response.status_code == 409 and key not in response.text
            fresh = await c.get("/api/lab/demo")
            assert (
                fresh.status_code == 200
                and fresh.json()["training_costs"][key]["import_ms"] is None
            )
    finally:
        writer.db.close()

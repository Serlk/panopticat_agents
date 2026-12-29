"""Real local cleanup and read-only reports, controlled adapters, no live subscriptions."""

import json
import sqlite3
import time
from unittest.mock import patch

import pytest

from worker import (
    displacement,
    experience,
    lab_metrics,
    lab_periods,
    retained_analysis,
    supervision,
    usage,
)
from worker.engine import Engine

from .test_providers import Fake, configure
from .test_read_reuse import rated, start
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


def purge(e, t):
    with patch(
        "worker.engine.time.time",
        return_value=time.time() + 86400 * (e.cfg.workspace_retention + 1),
    ):
        response = e.cleanup(t["task_id"])
    assert "assessment_v1" not in response and "erased_analysis_v1" not in response
    assert response["cleaned"] and not e.folder(t["task_id"]).exists()
    reloaded = e.get(t["task_id"])
    assert all(reloaded[k] == v for k, v in retained_analysis.ERASED.items())
    with pytest.raises(ValueError, match="cleaned"):
        e.task(t["task_id"])
    return reloaded


def report(e):
    pin = lab_periods.scope(e, "demo")
    since = int(time.time() // 86400 + 1) * 86400
    with patch("worker.lab_periods.time.time", return_value=since):
        result = lab_periods.read(
            e.cfg,
            {"demo": pin},
            lab_periods.Selection(projects=["demo"], days=7, lag=0),
        )
    [project] = result["projects"]
    [group] = project["groups"]
    return group["current"]


async def operator(e):
    e.register(e.cwd, "demo")
    configure(e, Fake("codex"), Fake("kimi"))
    t = await submit(e, provider="kimi", kind="research", role="researcher")
    supervision.rate(e, t["task_id"], supervision.stamp(t), 1)
    return e.get(t["task_id"])


@run
async def test_real_operator_rating_after_restart_is_analytics_only(e):
    t = await operator(e)
    before = report(e)
    assert before["accepted"] == 1 and before["retained"] == 0
    [cohort] = lab_metrics.cohorts(e, "demo")
    assert cohort["accepted"] == 1
    gone = purge(e, t)
    assert len(gone["erased_analysis_v1"]) == len(gone["assessment_v1"]) == 64
    assert not supervision.assessable(gone) and supervision.outcome(gone) is None
    assert experience.analysis_record(gone, {}, time.time()) is None
    assert lab_metrics.verified_outcome(gone, "kimi") == (None, None)
    assert displacement.outcome(gone, []) is None
    assert (
        displacement.outcome(gone, [], pin=retained_analysis.grant(e, "demo")) is True
    )
    restarted = Engine(e.cfg, e.cwd)
    try:
        assert report(restarted) == before | {"retained": 1}
        assert lab_metrics.cohorts(restarted, "demo") == [cohort]
    finally:
        restarted.db.close()
    assert not supervision.scores([gone])
    assert not any(
        k in json.dumps(before)
        for k in ("assessment_v1", "erased_analysis_v1", t["task"], t["summary"])
    )


async def reviewed(e, source_first):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    r = e.get(t["codex_rating"]["task"])
    before = report(e)
    assert before["accepted"] == 1 and before["reviews"] == 1
    for target in (t, r) if source_first else (r, t):
        purge(e, target)
        assert report(e) == before | {"retained": 1}
    t, r = e.get(t["task_id"]), e.get(r["task_id"])
    pin = retained_analysis.grant(e, "demo")
    assert displacement.outcome(t, [r], pin=pin) is True
    assert displacement.outcome(t, [], pin=pin) is None
    assert displacement.outcome(t, [r, r], pin=pin) is None
    assert lab_metrics.verified_outcome(t, t["owner"], pin=pin) == (None, None)
    assert not supervision.assessable(t) and not supervision.outcome(t)
    for changed in (
        {"branch": "foreign"},
        {"history_policy": "d" * 64},
        {"project": "other"},
        {"task_id": "f" * 32},
        {"analysis_verdict": -1},
        {"advisory": r["advisory"] | {"digest": "0" * 64}},
        {"erased_analysis_v1": "0" * 64},
        {"attempts": [r["attempts"][0] | {"failed": True}]},
        {"paths": []},
    ):
        assert displacement.outcome(t, [r | changed], pin=pin) is None
    e.db.execute("DELETE FROM jobs WHERE id=?", (r["task_id"],))
    lost = report(e)
    assert lost["retention_gaps"] == lost["unjudged"] == 1 and lost["accepted"] == 0
    assert lost["covered"] == 0


@run
async def test_automatic_assessment_when_source_expires_first(e):
    await reviewed(e, True)


@run
async def test_automatic_assessment_when_reviewer_expires_first(e):
    await reviewed(e, False)


@run
async def test_negative_override_keeps_paid_review_in_accounting(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    r = purge(e, e.get(t["codex_rating"]["task"]))
    supervision.rate(e, t["task_id"], supervision.stamp(t), -1)
    last = purge(e, e.get(t["task_id"]))
    assert (
        displacement.outcome(last, [r], pin=retained_analysis.grant(e, "demo")) is False
    )
    current = report(e)
    assert current["settled"] == current["retained"] == current["reviews"] == 1
    assert current["accepted"] == 0 and current["acceptance_seconds"]["samples"] == 0


@run
async def test_tampering_replacement_and_missing_evidence(e):
    t = await operator(e)
    row = purge(e, t)
    pin = retained_analysis.grant(e, "demo")
    other = row["operator_rating"]
    for fields in (
        {"operator_rating": other | {"at": other["at"] + 1}},
        {"operator_rating": other | {"value": -1}},
        {"operator_rating": other | {"value": True}},
        {"assessment_v1": None},
        {"erased_analysis_v1": "x"},
        {"project": "elsewhere"},
        {"task_id": "a" * 32},
        {"base_revision": "f" * 40},
        {"result_revision": "f" * 64},
        {"paths": ["extra"]},
        {"profile": {}},
        {"owner": "codex"},
        {"summary": "reintroduced"},
        {"attempts": []},
        {"scope_policy": "modified"},
        {"history_binding": "x"},
        {"kind": "task"},
        {"advisory": {"source": "a" * 32}},
    ):
        assert retained_analysis.historical(row | fields, [], pin) is None
    assert not retained_analysis.historical(row, [], (*pin[:2], "old"))
    e.cfg.allowed_projects["demo"].exclude.append("private/*")
    assert lab_metrics.cohorts(e, "demo")[0]["outcome_samples"] == 0
    e.cfg.allowed_projects["demo"].exclude.pop()
    e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
    assert retained_analysis.grant(e, "demo") is None
    assert lab_metrics.cohorts(e, "demo")[0]["outcome_samples"] == 0


@run
async def test_stale_before_cleanup_or_legacy_record_stays_unknown(e):
    t = await operator(e)
    t["summary"] = "different"
    e.save(t)
    first = purge(e, t)
    assert (
        retained_analysis.historical(first, [], retained_analysis.grant(e, "demo"))
        is None
    )
    t = await operator(e)
    del t["assessment_v1"]
    e.save(t)
    purge(e, t)
    data = report(e)
    assert data["retention_gaps"] == data["unjudged"] == 2
    assert data["retained"] == data["accepted"] == 0


@run
async def test_cleanup_can_finish_after_failed_save_and_wont_swallow_partial_failure(e):
    t = await operator(e)
    with (
        patch("worker.engine.shutil.rmtree", side_effect=PermissionError),
        pytest.raises(PermissionError),
    ):
        purge(e, t)
    assert e.folder(t["task_id"]).exists() and e.task(t["task_id"]) == t
    with (
        patch.object(e, "save", side_effect=sqlite3.OperationalError),
        pytest.raises(sqlite3.OperationalError),
    ):
        purge(e, t)
    assert not e.folder(t["task_id"]).exists() and e.task(t["task_id"]) == t
    purge(e, t)
    assert report(e)["retained"] == 1


@run
async def test_retained_decisions_are_not_visible_in_the_task_or_readonly_monitor(e):
    from worker import center

    from .test_monitor_history import paired

    t = await operator(e)
    gone = purge(e, t)
    app = center.app_for(e)
    for role in ("control", "read"):
        async with paired(e, app, role) as c:
            with patch.object(usage, "comparison", wraps=usage.comparison) as measured:
                response = await c.get("/api/monitor")
            assert response.status_code == 200
            assert bool(measured.call_args.kwargs["pins"]) == (role == "control")
            assert (
                gone["assessment_v1"] not in response.text
                and gone["erased_analysis_v1"] not in response.text
            )
            assert not any(
                item["task_id"] == gone["task_id"] for item in response.json()["tasks"]
            )


async def resumed(e, review_first):
    async def inspect(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_file", "path": "app.py"})
        return "s", {"summary": "ISSUES — app.py subtracts the two inputs."}, 100

    e.register(e.cwd, "demo")
    configure(e, Fake("codex", inspect), Fake("kimi"))
    e.daemon = e.cfg.codex_supervision = True
    t = await submit(
        e, provider="kimi", kind="analyze", role="researcher", paths=["app.py"]
    )
    i = t["task_id"]
    supervision.rate(e, i, supervision.stamp(t), 1)
    e.feedback(i, "Check once more", resume=True)
    await e.live[i]
    assert supervision.rating(e.get(i)) is None
    supervision.tick(e)
    r = e.all()[0]
    await e.live[r["task_id"]]
    supervision.tick(e)
    t = e.get(i)
    assert t["operator_rating"]["value"] == 1 and supervision.rating(t) == -1
    r = e.get(t["codex_rating"]["task"])
    before = report(e)
    assert before["accepted"] == 0 and before["settled"] == 1
    for target in (r, t) if review_first else (t, r):
        purge(e, target)
        assert displacement.outcome(e.get(i), [e.get(r["task_id"])]) is None
        assert report(e) == before | {"retained": 1}
        assert lab_metrics.verified_outcome(
            e.get(i), "kimi", pin=retained_analysis.grant(e, "demo")
        ) == (None, None)


@run
async def test_resumed_operator_then_codex_review_first(e):
    await resumed(e, True)


@run
async def test_resumed_operator_then_codex_source_first(e):
    await resumed(e, False)


@run
async def test_monitor_uses_current_registration_only_and_rechecks_after_read(e):
    from worker import center, monitor_history

    from .test_monitor_history import paired

    t = await operator(e)
    purge(e, t)
    app = center.app_for(e)
    original = monitor_history.offload
    checked = []

    async def drift(fn, *args):
        response = await original(fn, *args)
        if fn is monitor_history.render:
            pins = args[-2]
            checked.extend(pins.used)
            e.cfg.allowed_projects["demo"].exclude.append("private/**")
        return response

    async with paired(e, app, "control") as c:
        with patch.object(monitor_history, "offload", side_effect=drift):
            response = await c.get("/api/monitor")
        assert checked == ["demo"]
        assert response.status_code == 409


@run
async def test_no_archive_for_an_unrated_read_or_source_changes(e):
    e.register(e.cwd, "demo")
    configure(e, Fake("codex"), Fake("kimi"))
    t = await submit(e, provider="kimi", kind="analyze", role="researcher")
    gone = purge(e, t)
    assert "assessment_v1" not in gone and "erased_analysis_v1" not in gone
    stats = report(e)
    assert stats["retention_gaps"] == stats["unjudged"] == 1
    assert stats["accepted"] == stats["retained"] == 0


@run
async def test_no_reuse_of_decisions_in_review_or_task_resume(e):
    t = await operator(e)
    row = purge(e, t)
    i = row["task_id"]
    for fn, args in (
        (e.feedback, (i, "continue", False, True)),
        (e.approve, (i, row["result_revision"], "review")),
        (e.apply, (i, row["result_revision"])),
        (supervision.rate, (e, i, supervision.stamp(row), 1)),
    ):
        with pytest.raises(ValueError):
            fn(*args)
    assert e.get(i) == row and not row.get("approval")


@run
async def test_copied_receipt_under_another_primary_key_does_not_duplicate_credit(e):
    gone = purge(e, await operator(e))
    e.db.execute("INSERT INTO jobs VALUES(?,?,?)", ("1" * 32, "demo", json.dumps(gone)))
    assert report(e)["retained"] == 1
    [cohort] = lab_metrics.cohorts(e, "demo")
    assert cohort["accepted"] == cohort["outcome_samples"] == 1


@run
async def test_report_rechecks_configuration_after_aggregation(e):
    from worker import center, lab_api

    from .test_monitor_history import paired

    t = await operator(e)
    purge(e, t)
    app = center.app_for(e, live=True)
    before = e.cfg.model_copy(deep=True)
    revoked = e.cfg.model_copy(deep=True)
    revoked.allowed_projects["demo"].exclude.append("private/**")

    def snapshot(engine, pid):
        [cohort] = lab_metrics.cohorts(engine, pid)
        assert cohort["outcome_samples"] == 1
        return {"private": "not for delivery"}

    async with paired(e, app, "control") as c:
        with (
            patch.object(center, "load", side_effect=[before, revoked]),
            patch.object(lab_api, "view", side_effect=snapshot),
        ):
            response = await c.get("/api/lab/demo")
        assert response.status_code == 409 and "private" not in response.text

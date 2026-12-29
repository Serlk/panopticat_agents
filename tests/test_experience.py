"""Verify projections using disposable repositories, synthetic events and fake providers."""

import json
import time
from unittest.mock import patch

import pytest

from worker import experience, runtime, supervision, trees

from .test_file_view import commit
from .test_profiles import put
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


def by_status(view, status):
    return next(row for row in view["entries"] if row["status"] == status)


@host
@run
async def test_exact_review_and_history(e):
    with patch.object(runtime, "invoke", fix):
        task = await submit(e)
        key = task["task_id"]
        result = task["result_revision"]
        assert experience.snapshot(e, "demo")["entries"] == []
        await e.test(key)
        pages(e, key)
        e.approve(key, result, "Checked the sum in the disposable fixture")
        approved = experience.snapshot(e, "demo")
        review = by_status(approved, "APPROVED")
        assert review["result_digest"] == review["tests"][-1]["revision"] == result
        assert review["freshness"] == "CURRENT"
        before_apply = time.time()
        e.apply(key, result)
        view = await experience.async_snapshot(e, "demo")
        integrated = by_status(view, "INTEGRATED")
        assert integrated["revision"] == view["current_revision"]
        assert integrated["freshness"] == "CURRENT"
        assert integrated["verified_at"] == review["verified_at"]
        past = experience.snapshot(e, "demo", before=before_apply)
        assert not any(row["status"] == "INTEGRATED" for row in past["entries"])
        assert all(row["at"] <= before_apply for row in past["timeline"])
        assert any(row["event"] == "REVIEW_APPROVED" for row in past["timeline"])
        assert not any(
            row["event"] == "INTEGRATION_COMPLETED" for row in past["timeline"]
        )
        assert str(e.cwd) not in json.dumps(view)
        assert "Checked the sum" not in json.dumps(
            view
        ) and "tests_passed" not in json.dumps(view)
        e.apply(key, result, rollback=True)
        reverted = experience.snapshot(e, "demo")
        assert by_status(reverted, "ROLLED_BACK")["freshness"] == "CURRENT"
        assert not any(row["status"] == "INTEGRATED" for row in reverted["entries"])


@host
def test_bound_knowledge_and_stale(e):
    (e.cwd / "guide.md").write_text("private body example")
    (e.cwd / "private-token.md").write_text("name should not be returned")
    (e.cwd / "linked.md").symlink_to("guide.md")
    commit(e.cwd)
    start = time.time()
    rev = trees.head(e.cwd)
    put(e, text=f'knowledge=["guide.md","private-token.md"]\nverified_revision="{rev}"')
    first = experience.snapshot(e, "demo")
    doc = by_status(first, "PROFILE_VERIFIED")
    assert doc["freshness"] == "CURRENT"
    assert doc["files"][0]["path"] == "guide.md"
    assert doc["files"][0]["algorithm"] == "git-oid"
    assert "private-token.md" not in json.dumps(first)
    assert "private body example" not in json.dumps(first)
    assert experience.snapshot(e, "demo", before=start)["entries"] == []
    (e.cwd / "guide.md").write_text("changed")
    commit(e.cwd)
    second = experience.snapshot(e, "demo")
    assert by_status(second, "PROFILE_VERIFIED")["freshness"] == "STALE"
    assert by_status(second, "PROFILE_VERIFIED")["files"] == doc["files"]
    put(e, text='knowledge=["linked.md"]', version=1)
    assert not experience.snapshot(e, "demo")["entries"]


def synthetic_analysis(e, **fields):
    now = time.time() - 5
    task = {
        "task_id": "a" * 32,
        "project": "demo",
        "root": str(e.cwd),
        "status": "COMPLETED",
        "kind": "analyze",
        "phase": "analyze",
        "owner": "kimi",
        "provider": "kimi",
        "authors": ["kimi"],
        "paths": ["app.py"],
        "static_read": True,
        "result_revision": "1" * 64,
        "base_hash": "1" * 64,
        "base_revision": trees.head(e.cwd),
        "branch": trees.branch(e.cwd),
        "summary": "sensitive model prose",
        "created": now - 1,
        "attempts": [
            {
                "provider": "kimi",
                "failed": False,
                "end": now,
                "inspection": {"files_read": {"app.py": "2" * 64}},
            }
        ],
        **fields,
    }
    return task


def persist(e, task):
    e.db.execute(
        "INSERT OR REPLACE INTO jobs VALUES(?,?,?)",
        (task["task_id"], task["project"], json.dumps(task)),
    )


@host
def test_operator_stamp_files_and_negative_ratings(e):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e)
    task["operator_rating"] = {
        "stamp": supervision.stamp(task),
        "value": 1,
        "at": time.time() - 1,
    }
    persist(e, task)
    accepted = by_status(experience.snapshot(e, "demo"), "ANALYSIS_ACCEPTED")
    assert accepted["source"] == "OPERATOR_RATING"
    assert accepted["files"] == [
        {"path": "app.py", "digest": "2" * 64, "algorithm": "sha256"}
    ]
    assert accepted["freshness"] == "CURRENT"
    e.cfg.allowed_projects["demo"].exclude = ["app.py"]
    assert by_status(experience.snapshot(e, "demo"), "ANALYSIS_ACCEPTED")["files"] == []
    task["operator_rating"]["value"] = -1
    persist(e, task)
    negative = by_status(experience.snapshot(e, "demo"), "ANALYSIS_REJECTED")
    assert negative["type"] == "negative"
    task["summary"] = "different model result"
    persist(e, task)
    assert experience.snapshot(e, "demo")["entries"] == []


@host
def test_linked_review_requires_same_digest_and_scope(e):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e)
    stamp = supervision.analysis_stamp(task)
    reviewer = {
        **task,
        "task_id": "b" * 32,
        "provider": "codex",
        "owner": "codex",
        "role": "code_reviewer",
        "advisory": {
            "source": task["task_id"],
            "analysis": stamp,
            "digest": task["result_revision"],
            "base": task["base_revision"],
            "branch": task["branch"],
        },
        "analysis_verdict": 1,
        "attempts": [task["attempts"][0] | {"provider": "codex"}],
    }
    task["codex_rating"] = {
        "stamp": stamp,
        "value": 1,
        "at": task["attempts"][0]["end"],
        "task": reviewer["task_id"],
    }
    persist(e, task)
    assert experience.snapshot(e, "demo")["entries"] == []
    persist(e, reviewer)
    accepted = by_status(experience.snapshot(e, "demo"), "ANALYSIS_ACCEPTED")
    assert (
        accepted["source"] == "ANALYSIS_RATED"
        and accepted["review_task"] == reviewer["task_id"]
    )
    reviewer["advisory"]["base"] = "f" * 40
    persist(e, reviewer)
    assert experience.snapshot(e, "demo")["entries"] == []


def test_history_scope_limit_and_no_payload(e):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e)
    foreign = task | {"task_id": "b" * 32, "root": "/other-root"}
    persist(e, task)
    persist(e, foreign)
    for project, job in [("demo", task), ("demo", foreign), ("other", task)]:
        e.emit(
            "TASK_STARTED",
            job,
            project=project,
            at=time.time() - 1,
            payload={"reason": "synthetic private note"},
        )
    with patch.object(
        experience,
        "read_git",
        return_value={
            "current": None,
            "docs": {},
            "branch": None,
            "repository": None,
        },
    ):
        view = experience.snapshot(e, "demo", limit=1)
    assert view["current_revision"] is None
    assert len(view["timeline"]) == 1
    assert view["timeline"][0]["task_id"] == task["task_id"]
    assert "synthetic private note" not in json.dumps(view)
    with pytest.raises(ValueError):
        experience.snapshot(e, "demo", limit=1000)
    with pytest.raises(ValueError):
        experience.snapshot(e, "demo", before=float("nan"))
    with pytest.raises(ValueError):
        experience.snapshot(e, "other")


@run
async def test_scope_revocation_during_async_snapshot(e):
    e.register(e.cwd, "demo")
    import asyncio

    async def block(*_args):
        e.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
        return {"current": None, "docs": {}, "branch": None, "repository": None}

    with (
        patch.object(asyncio, "to_thread", side_effect=block),
        pytest.raises(ValueError),
    ):
        await experience.async_snapshot(e, "demo")


def test_review_signals_are_advisory():
    report = experience.change_risk(
        ["auth/token.py", "Cargo.lock"],
        overlapping=["Cargo.lock"],
        negative_paths=["auth/token.py"],
        dependent_paths=["auth/token.py"],
    )
    assert report == {
        "signals": [
            "BUILD_INPUT_CHANGED",
            "CONCURRENT_CHANGE",
            "KNOWN_DEPENDENTS",
            "PRIOR_NEGATIVE_EVIDENCE",
            "SENSITIVE_SUBSYSTEM",
        ],
        "requires_independent_review": True,
    }
    with pytest.raises(ValueError):
        experience.change_risk(["../bad"])


@host
@run
async def test_failed_tests_and_later_rejection_are_separate_evidence(e):
    async def broken(_cfg, _folder, _prompt, _sid, execute):
        result = await execute("sed -i 's/a-b/a*b/' app.py")
        assert result["code"] == 0
        return None, {"summary": "tests claim success"}, 0

    with patch.object(runtime, "invoke", broken):
        task = await submit(e)
        key = task["task_id"]
        result = task["result_revision"]
        assert (await e.test(key))["exit"] != 0
        failure = by_status(experience.snapshot(e, "demo"), "TEST_FAILED")
        assert failure["tests"][-1]["revision"] == result
        assert failure["tests"][-1]["exit"] != 0
        with pytest.raises(ValueError):
            e.approve(key, result, "No approval without passing checks")
        e.reject(key, "Disposable fixture rejection")
        rejected = experience.snapshot(e, "demo")
        assert by_status(rejected, "REJECTED")["type"] == "negative"
        assert by_status(rejected, "TEST_FAILED")["tests"] == failure["tests"]
        assert "Disposable fixture rejection" not in json.dumps(rejected)


@host
@run
async def test_history_api_is_control_only(e):
    import httpx

    from worker.center import ORIGIN, app_for

    e.register(e.cwd, "demo")
    app = app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        endpoint = "/api/lab/demo/experience"
        assert (await client.get(endpoint)).status_code == 401
        client.headers["origin"] = ORIGIN
        for role, status_code in (("read", 403), ("control", 200)):
            client.cookies.clear()
            pair = (await client.post("/api/session", json={})).json()
            e.pair({"code": pair["code"], "role": role})
            view = await client.get(endpoint)
            assert view.status_code == status_code
        view = (await client.get(endpoint)).json()
        assert view["project"] == "demo" and view["current_revision"] == trees.head(
            e.cwd
        )
        assert not view["entries"]
        assert (await client.get(endpoint, params={"before": -1})).status_code == 409
        assert (await client.get("/api/lab/foreign/experience")).status_code == 409

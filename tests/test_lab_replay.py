"""Chronological, scoped replay against disposable stores only."""

import json
import time
from unittest.mock import patch

import httpx

from worker import experience as ex
from worker import lab_registry as reg
from worker import lab_replay as replay
from worker import runtime, skill_evidence, trees
from worker.admin import identity
from worker.center import ORIGIN, app_for

from .test_experience import persist, synthetic_analysis
from .test_profiles import put
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


def lab(e, at, name):
    ns = reg.scope(e, "demo")
    return -e.db.execute(
        "INSERT INTO lab_history(scope,kind,id,version,status,digest,at) VALUES(?,?,?,?,?,?,?)",
        (ns, "model", name, 1, "CANDIDATE", "f" * 64, at),
    ).lastrowid


def view(e, before=None, token=None, limit=1):
    cursor = replay.resume(token, before)
    state = ex.request(e, "demo", cursor.get("before", before), limit)
    state["replay"] = cursor
    return replay.page(e, "demo", state, {"repository": "a" * 24})


def test_ties_freeze_both_logs_including_backdated_insert(e):
    e.register(e.cwd, "demo")
    t = synthetic_analysis(e, created=1)
    persist(e, t)

    def event(at):
        e.emit("TASK_STARTED", t, at=at)
        return e.db.execute("SELECT max(event_id) FROM events").fetchone()[0]

    newer = event(9)
    first = event(8)
    second = event(8)
    earlier = event(7)
    a = lab(e, 8, "a")
    b = lab(e, 8, "b")
    old = lab(e, 6, "old")
    page = view(e, 10)
    event(8)
    lab(e, 8, "late")
    seen = []
    for _ in range(12):
        seen.extend(row["id"] for row in page["timeline"])
        if not page["more"]:
            break
        page = view(e, token=page["next_cursor"])
    assert seen == [newer, second, first, b, a, earlier, old]
    assert not page["more"]


def test_sparse_events_make_progress_and_validate_older_job(e):
    e.register(e.cwd, "demo")
    t = synthetic_analysis(e, created=1)
    for i in range(ex.MAX_TASKS + 4):
        persist(e, t | {"task_id": f"{i:032x}", "created": i + 1})
    t["task_id"] = "0" * 32
    e.emit("TASK_STARTED", t, at=900)
    for i in range(10):
        e.emit("TOOL_COMPLETED", t, at=901 + i, payload={"tool": "private command"})
    page = view(e, 1000)
    assert page["more"] and not page["timeline"]
    page = view(e, token=page["next_cursor"])
    assert page["more"] and not page["timeline"]
    page = view(e, token=page["next_cursor"])
    assert page["timeline"][0]["task_id"] == t["task_id"]
    assert "private" not in json.dumps(page)


def test_cutoff_hides_future_mutable_fields_and_uses_real_git_event(e):
    e.register(e.cwd, "demo")
    t = synthetic_analysis(e, created=1, updated=30, owner="codex")
    persist(e, t)
    e.emit("TASK_STARTED", t | {"owner": "kimi"}, at=4)
    for at, repo, rev in ((3, "a", "b"), (5, "c", "d"), (25, "a", "e")):
        e.emit(
            "HEAD_CHANGED",
            project="demo",
            source="git",
            at=at,
            payload={
                "repository_id": repo * 24,
                "head": rev * 40,
                "observation": True,
                "branch": "private-name",
            },
        )
    with patch.object(
        ex,
        "read_git",
        return_value={
            "current": "e" * 40,
            "branch": "main",
            "repository": "a" * 24,
            "docs": {},
        },
    ):
        past = ex.snapshot(e, "demo", before=20)
    assert not past["entries"]
    assert past["timeline"][0]["provider"] == "kimi"
    assert past["current_revision"] == "e" * 40
    history = view(e, 20, limit=30)
    assert history["observed_head"] == {"at": 3, "revision": "b" * 40}
    assert "private-name" not in json.dumps(history)
    assert view(e, 2)["observed_head"] is None


def test_attempt_selection_is_not_a_skill_read(e):
    e.register(e.cwd, "demo")
    data = {
        "attempt": 1,
        "revision": "3" * 40,
        "tool": "workspace.read_skill",
        "skill": "test",
    }
    t = synthetic_analysis(
        e,
        created=1,
        owner="codex",
        model="future-model",
        attempts=[
            {
                "provider": "kimi",
                "at": 1,
                "assigned_base": "3" * 40,
                "profile_version": 1,
                "assigned_model": "fixture-first",
            }
        ],
        profile={"version": 1, "selected": {"test": "5" * 64, "unread": "7" * 64}},
    )
    policy = trees.digest(sorted(e.project("demo").exclude))
    t.update(
        history_binding=identity(e.cwd),
        history_policy=policy,
        shared_scope=True,
        scope_policy=policy,
    )
    t["attempts"][0]["inspection"] = {
        "static_read": True,
        "selected": ["test", "unread"],
        "skills_read": ["test"],
    }
    skill_evidence.begin(t, t["profile"]["selected"])
    persist(e, t)
    old = t | {"owner": "kimi"}
    e.emit("PROVIDER_ASSIGNED", old, at=2, payload={"attempt": 1, "provider": "kimi"})
    e.emit("TOOL_COMPLETED", old, at=3, payload=data)
    for foreign in [
        {"attempt": 2},
        {"revision": "9" * 40},
        {"skill": "../../x"},
        {"skill": "other"},
        {"skill": "unread"},
    ]:
        e.emit("TOOL_COMPLETED", old, at=4, payload=data | foreign)
    e.emit("FALLBACK_ACTIVATED", t, at=5, payload={"from": "kimi", "to": "codex"})
    page = view(e, 6, limit=20)
    handoff, skill, assignment = page["timeline"]
    assert handoff["previous_provider"] == "kimi" and handoff["provider"] == "codex"
    assert (skill["skill"], skill["digest"], skill["attempt"]) == ("test", "5" * 64, 1)
    assert assignment["assigned_model"] == "fixture-first" and "skill" not in assignment
    assert "future-model" not in json.dumps(page) and "unread" not in json.dumps(page)
    persist(e, t | {"scope_policy": "0" * 64})
    assert "fixture-first" not in json.dumps(view(e, 6, limit=20))
    persist(e, t | {"history_binding": "removed"})
    assert "fixture-first" not in json.dumps(view(e, 6, limit=20))
    persist(e, t)
    with patch.object(ex.file_view, "project_git", side_effect=ValueError):
        page = view(e, 6, limit=20)
    assert "fixture-first" not in json.dumps(page) and "skill" not in json.dumps(page)


@host
@run
async def test_review_rollback_and_test_ledger_keep_same_revision(e):
    with patch.object(runtime, "invoke", fix):
        t = await submit(e)
        key, revision = t["task_id"], t["result_revision"]
        await e.test(key)
        pages(e, key)
        e.approve(key, revision, "Independent check of disposable task")
        e.apply(key, revision)
        before = time.time()
        e.apply(key, revision, rollback=True)
    records = {x["event"]: x for x in ex.snapshot(e, "demo")["timeline"]}
    assert records["REVIEW_APPROVED"]["test_at"] == records["TEST_COMPLETED"]["at"]
    for event in (
        "TEST_COMPLETED",
        "REVIEW_APPROVED",
        "INTEGRATION_COMPLETED",
        "INTEGRATION_ROLLED_BACK",
    ):
        assert records[event]["digest"] == revision
    assert "INTEGRATION_ROLLED_BACK" not in {
        x["event"] for x in ex.snapshot(e, "demo", before=before)["timeline"]
    }
    assert "replay" not in json.dumps([x["sanitized_payload"] for x in e.events()])
    assert "Independent check" not in json.dumps(records)


@run
async def test_access_and_cursor_rebinding(e):
    put(e)
    t = synthetic_analysis(e, created=1)
    persist(e, t)
    for i in range(44):
        e.emit("TASK_STARTED", t, at=i + 10)
    url = "/api/lab/demo/experience"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
    ) as client:
        token = ""
        for role in ("control", "read"):
            client.cookies.clear()
            session = (await client.post("/api/session", json={})).json()
            e.pair({"code": session["code"], "role": role})
            if role == "read":
                assert (
                    await client.get(url, params={"cursor": token})
                ).status_code == 403
                break
            first = (await client.get(url, params={"before": 60})).json()
            token = first["next_cursor"]
            assert len(first["timeline"]) == 40
            second = (await client.get(url, params={"cursor": token})).json()
            assert len(second["timeline"]) == 4 and second["before"] == 60
            for params in (
                {"before": 60, "cursor": token},
                {"cursor": token + "!"},
                {"cursor": "x" * 2049},
            ):
                assert (await client.get(url, params=params)).status_code == 409
            e.cfg.allowed_projects["demo"].exclude.append("private")
            assert (await client.get(url, params={"cursor": token})).status_code == 409


def test_nested_repositories_cannot_hide_root_observation(e):
    e.register(e.cwd, "demo")
    for at in range(1, 151):
        e.emit(
            "HEAD_CHANGED",
            project="demo",
            source="git",
            at=at,
            payload={
                "repository_id": ("a" if at == 1 else "b") * 24,
                "head": "f" * 40,
                "observation": True,
            },
        )
    assert view(e, 200)["observed_head"] == {"revision": "f" * 40, "at": 1}


def test_backdated_first_report_does_not_change_permissions(e):
    from worker import rag_reports

    e.register(e.cwd, "demo")
    lab(e, 5, "first")
    lab(e, 4, "second")
    with patch.object(
        rag_reports, "binding", return_value=(reg.scope(e, "demo"), "3" * 64)
    ):
        page = view(e, 10)
        e.db.execute(
            "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
            (
                reg.scope(e, "demo"),
                rag_reports.KIND,
                "report",
                1,
                "2" * 64,
                json.dumps({"policy": "3" * 64}),
            ),
        )
        second = view(e, token=page["next_cursor"])
        assert second["timeline"][0]["artifact_id"] == "second"

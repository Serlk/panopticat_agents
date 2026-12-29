"""Current grants qualify historical evidence. Never run real providers."""

import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import (
    cloud,
    profiles,
    routing,
    routing_scope,
    strata_access,
    supervision,
    trees,
)
from worker.engine import Engine

from .test_providers import Fake, configure
from .test_routing_history import add, sample
from .test_strata_drafts import finish, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run, submit


def rate_rows(e, count=3, **kwargs):
    for i in range(count):
        row = add(e, i, **kwargs)
        add(
            e,
            i,
            **kwargs,
            operator_rating={"stamp": supervision.stamp(row), "value": 1, "at": 10 + i},
        )


def recent(e):
    return routing.decide(e, profiles.stored(e, "demo")[1], "source_analysis")["reason"]


@pytest.mark.parametrize(
    "field",
    [
        "history_binding",
        "history_policy",
        "root",
        "shared_scope",
        "read_pin",
        "project",
    ],
)
def test_filtered_before_six_and_ten_even_with_equal_index_prefix(e, field):
    task = sample(e)
    scope = routing_scope.current(e, "demo")
    for i in range(5):
        add(e, i, owner="codex", kind="task", role="developer", status="REJECTED")
    assert recent(e) == "recent_failures"
    assert e.providers.choose(task)[0] == "kimi"
    for i in range(10, 30):
        row = add(e, i, owner="codex")
        row[field] = {"shared_scope": True, "project": "other"}.get(
            field, str(row.get(field)) + "-old"
        )
        row["scope_policy"] = task["history_policy"]
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(row), row["task_id"])
        )
    assert recent(e) == "recent_failures"
    result = e.provider_jobs(
        "demo", category="source_analysis", scope=scope, owners=["codex"]
    )
    assert [int(r["task_id"], 16) for r in result] == list(range(4, -1, -1))
    assert e.providers.choose(task)[0] == "kimi"


def test_replacement_at_same_path_and_exclusions_start_cold(e):
    task = sample(e)
    rate_rows(e)
    assert e.providers.choose(task)[1].startswith("adaptive")
    e.cfg.allowed_projects["demo"].exclude.append("private/*")
    with patch.object(e, "start"):
        fresh = e.get(e.submit(job(kind="analyze", role="researcher"))["task_id"])
    assert fresh["history_policy"] != task["history_policy"]
    assert e.providers.choose(fresh)[0] == "codex"
    record = {}
    assert e.providers.choose(task, observation=record)[0] == "codex" and not record
    e.cfg.allowed_projects["demo"].exclude.pop()
    assert e.providers.choose(task)[0] == "kimi"
    # Same HEAD, same branch and same directory string. The Git directory is new.
    import shutil

    (e.cwd / ".git").rename(e.cwd / ".old")
    shutil.copytree(e.cwd / ".old", e.cwd / ".git")
    with patch.object(e, "start"):
        replacement = e.get(e.submit(job(kind="analyze", role="researcher"))["task_id"])
    assert task["history_binding"] != replacement["history_binding"]
    assert e.providers.choose(replacement)[0] == "codex"


def test_shared_and_direct_ratings_are_distinct(e):
    task = sample(e)
    shared = task | {"shared_scope": True, "scope_policy": task["history_policy"]}
    rate_rows(e, shared_scope=True, scope_policy=task["history_policy"])
    assert e.providers.choose(shared)[0] == "kimi"
    assert e.providers.choose(task)[0] == "codex"
    rate_rows(e, shared_scope=True, scope_policy="invalid")
    assert e.providers.choose(shared)[0] == "codex"


def test_global_slots_survive_scope_changes(e):
    task = sample(e)
    for owner in ("codex", "kimi"):
        e.providers.save("provider/" + owner, limit=1)
    add(e, 1, owner="codex", status="RUNNING", history_binding="former")
    add(e, 2, owner="kimi", project="elsewhere", status="RUNNING")
    assert e.providers.choose(task) == (None, "capacity")
    add(e, 2, owner="kimi", project="elsewhere", status="COMPLETED")
    assert e.providers.choose(task)[0] == "kimi"


def test_restart_adds_sparse_indexes_without_rewriting_history(e):
    task = sample(e)
    rate_rows(e)
    for name in ("jobs_scoped_terminal", "jobs_scoped_owner"):
        e.db.execute("DROP INDEX " + name)
    rows = e.db.execute("SELECT id,body FROM jobs ORDER BY id").fetchall()
    for attempt in range(2):
        restored = Engine(e.cfg, e.cwd)
        try:
            assert (
                restored.db.execute("SELECT id,body FROM jobs ORDER BY id").fetchall()
                == rows
            )
            assert restored.providers.choose(task)[0] == "kimi"
            if attempt == 0 and sqlite3.sqlite_version_info < (3, 43):
                assert restored.routing_index_status() == "DEFERRED"
                restored.build_routing_indexes()
            assert (
                restored.db.execute(
                    "SELECT count(*) FROM sqlite_master WHERE name LIKE 'jobs_scoped_%'"
                ).fetchone()[0]
                == 2
            )
        finally:
            restored.db.close()


def read():
    return job(kind="analyze", role="researcher", paths=["app.py"], complexity="small")


@run
async def test_local_trial_graduation_isolated_by_model_grant_and_policy(e):
    setup(e)
    j = read()
    tasks = []
    for _ in range(3):
        t = await finish(e, e.submit(j, allow_local_routing=True)["task_id"])
        supervision.rate(e, t["task_id"], supervision.stamp(t), 1)
        tasks.append(e.get(t["task_id"]))
    with patch.object(e, "all", side_effect=AssertionError("full history")):
        assert supervision.local_route(e, j) == "QUALIFIED"
        for change in (
            {"read_pin": "old"},
            {"strata_model": "other"},
            {"strata_model": None},
            {"history_binding": None},
            {"history_policy": "old"},
            {"shared_scope": True, "scope_policy": tasks[0]["history_policy"]},
        ):
            for t in tasks:
                e.db.execute(
                    "UPDATE jobs SET body=? WHERE id=?",
                    (json.dumps(t | change), t["task_id"]),
                )
            assert supervision.local_route(e, j) == "TRIAL", change
        for t in tasks:
            e.db.execute(
                "UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), t["task_id"])
            )
        assert supervision.local_route(e, j) == "QUALIFIED"
        e.cfg.allowed_projects["demo"].exclude.append("private/*")
        assert supervision.local_route(e, j) == "TRIAL"
        add(e, 123, status="RUNNING", owner="strata", history_binding="old")
        assert supervision.local_route(e, j) == "BUSY"


def test_trial_checks_access_again_before_history(e):
    setup(e)
    with (
        patch.object(supervision, "local_state", return_value="AVAILABLE"),
        patch.object(e, "read_project", side_effect=ValueError("revoked")),
    ):
        assert supervision.local_route(e, read()) == "ACCESS_DENIED"


def test_linked_strata_has_no_directory_binding_and_needs_current_parent(e):
    setup(e)
    e.daemon = True
    linked = e.cwd.parent / "linked"
    trees.git(e.cwd, "worktree", "add", "--detach", str(linked), "HEAD")
    pid = e.register(linked, watch=True)
    assert strata_access.enroll(e)["granted"] == 2
    j = read().model_copy(update={"project": pid})
    with patch.object(e, "start"):
        t = e.get(e.submit(j, allow_local_routing=True)["task_id"])
    assert not t["history_binding"] and t["read_pin"]
    assert supervision.local_route(e, j) == "TRIAL_PENDING"
    e.cfg.allowed_projects["demo"].exclude.append("new/*")
    assert supervision.local_route(e, j) == "TRIAL"
    e.providers.save("strata-root/demo", revoked=True)
    assert supervision.local_route(e, j) == "ACCESS_DENIED"


def test_linked_cloud_requires_layout_pin_not_marker_inode(e):
    linked = e.cwd.parent / "linked"
    trees.git(e.cwd, "worktree", "add", "--detach", str(linked), "HEAD")
    with (
        patch.object(cloud, "home", return_value=e.cwd.parent),
        patch.object(e, "start"),
    ):
        e.daemon = True
        e.cfg.allowed_projects = {}
        e.cfg.registered_cloud_providers = ["codex", "kimi"]
        e.register(e.cwd, watch=True)
        pid = e.register(linked, watch=True)
        t = e.get(e.submit(read().model_copy(update={"project": pid}))["task_id"])
        access = e.project(pid)
        scope = routing_scope.for_task(e, t, access)
        assert scope and t["routing_pin"] == strata_access.resolve(e, pid).pin
        assert t["output_binding"] and not t["history_binding"]
        for key in ("routing_pin", "history_policy"):
            assert not routing_scope.for_task(e, t | {key: None}, access)


@run
async def test_supervisor_does_not_send_old_result_for_review(e):
    codex = Fake("codex")
    configure(e, codex, Fake("kimi"))
    e.daemon = True
    e.cfg.codex_supervision = True
    t = await submit(
        e, provider="kimi", kind="analyze", role="researcher", paths=["app.py"]
    )
    assert supervision.eligibility(t) == "PENDING"
    e.cfg.allowed_projects["demo"].exclude.append("other/*")
    supervision.tick(e)
    assert len(e.all()) == 1 and not e.live and not codex.calls


@run
async def test_frozen_priority_requires_its_original_scope(e):
    sample(e)
    e.db.execute("DELETE FROM provider_state WHERE id='chains'")
    for i in range(5):
        add(e, i, status="REJECTED")
    with patch.object(e, "start"):
        t = e.get(e.submit(read())["task_id"])
    assert t["profile"]["reason"] == "recent_failures"
    assert e.providers.choose(t)[0]
    e.cfg.allowed_projects["demo"].exclude.append("private/*")
    assert e.providers.choose(t) == (None, "profile_changed")
    assert e.providers.choose(t | {"provider": "kimi"})[0] == "kimi"
    await e.schedule(t["task_id"])
    waiting = e.get(t["task_id"])
    assert (
        waiting["status"] == "WAITING_FOR_PROVIDER"
        and waiting["reason"] == "profile_changed"
    )
    assert not waiting["attempts"] and not any(
        a.calls for a in e.providers.adapters.values()
    )
    e.cfg.allowed_projects["demo"].exclude.pop()
    assert e.providers.choose(waiting)[0] == "codex"


@run
async def test_stale_local_trial_cannot_auto_start(e):
    setup(e)
    with patch.object(e, "start"):
        task = e.get(e.submit(read(), allow_local_routing=True)["task_id"])
    assert task["automatic_local"]
    assert e.providers.choose(task)[0] == "strata"
    e.cfg.allowed_projects["demo"].exclude.append("other/*")
    assert e.providers.choose(task) == (None, "profile_changed")
    await e.schedule(task["task_id"])
    waiting = e.get(task["task_id"])
    assert (
        waiting["status"] == "WAITING_FOR_PROVIDER"
        and waiting["reason"] == "profile_changed"
    )
    assert not waiting["attempts"] and not e.providers.adapters["strata"].client.calls


@run
async def test_live_ratings_control_only_revalidate_and_do_not_mix_modes(e):
    from worker import center

    from .test_monitor_history import paired

    t = sample(e)
    rate_rows(e)
    row = add(e, 77, shared_scope=True, scope_policy=t["history_policy"])
    add(
        e,
        77,
        shared_scope=True,
        scope_policy=t["history_policy"],
        operator_rating={"stamp": supervision.stamp(row), "value": -1},
    )
    path = "/api/providers/ratings/demo"
    app = center.app_for(e)
    async with paired(e, app, "read") as guest, paired(e, app, "control") as owner:
        assert (await guest.get(path)).status_code == 403
        response = await owner.get(path)
        assert response.status_code == 200
        assert {
            (r["shared"], r["good"], r["total"]) for r in response.json()["samples"]
        } == {(False, 3, 3), (True, 0, 1)}
        assert (
            str(e.cwd) not in response.text
            and t["history_binding"] not in response.text
        )
        actual = routing_scope.report

        def change(*args):
            result = actual(*args)
            e.cfg.allowed_projects["demo"].exclude.append("private/*")
            return result

        with patch.object(routing_scope, "report", side_effect=change):
            assert (await owner.get(path)).status_code == 409
        assert not (await owner.get(path)).json()["samples"]
        assert not any(adapter.calls for adapter in e.providers.adapters.values())


def test_old_history_cannot_exhaust_operator_report_budget(e):
    sample(e)
    rate_rows(e)
    old = e.get(f"{0:032x}") | {"history_binding": "previous"}
    with e.transaction():
        e.db.executemany(
            "INSERT INTO jobs VALUES(?,?,?)",
            (
                (k, "demo", json.dumps(old | {"task_id": k}))
                for k in (f"{i:032x}" for i in range(10, 4110))
            ),
        )
    permissions = routing_scope.permissions(e, "demo")
    (item,) = routing_scope.report(e.cfg, "demo", permissions)["samples"]
    assert item["total"] == 3 and item["ready"]
    e.db.execute(
        "UPDATE jobs SET body=json_set(body,'$.history_binding',?)",
        (next(iter(permissions)).binding,),
    )
    with pytest.raises(ValueError, match="history too large"):
        routing_scope.report(e.cfg, "demo", permissions)

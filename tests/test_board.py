import json
from unittest.mock import patch

import httpx
import pytest

from worker import board, discovery
from worker.center import ORIGIN, Action, app_for, perform, view
from worker.engine import Engine, Job
from worker.observe import record

from .test_system import e as e  # noqa: PLC0414
from .test_system import fixture, job, run


def test_local_discovery(tmp_path):
    home = tmp_path
    repo = home / "Documents" / "group" / "repo"
    git = repo / ".git"
    (git / "refs/heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main")
    (git / "refs/heads/main").write_text("a" * 40)
    assert discovery.metadata(repo) == ("main", "a" * 40)
    other = home / "dev" / "second"
    other.mkdir(parents=True)
    (other / ".git").write_text("gitdir: /forbidden")
    assert discovery.metadata(other) == ("UNKNOWN", "UNKNOWN")
    for p in [".private", "vendor", "node_modules"]:
        (home / "dev" / p / ".git").mkdir(parents=True)
    extra = home / "elsewhere"
    extra.mkdir()
    (home / "dev" / "link").symlink_to(extra)
    (home / ".codex").mkdir()
    (home / ".codex/config.toml").write_text(
        f'[projects."{extra}"]\n[projects."{repo}"]\n[projects."{home.parent}"]'
    )
    assert set(discovery.discover(home)) == {repo, other, extra}
    (git / "HEAD").write_text("ref: refs/heads/../../outside")
    assert discovery.metadata(repo) == ("UNKNOWN", "UNKNOWN")


def test_turns(e):
    e.register(e.cwd)

    def send(kind, turn):
        record(
            e,
            e.cwd,
            {
                "kind": kind,
                "session": "private-session",
                "turn": turn,
                "id": turn,
                "prompt": "private-text",
                "tool": "untrusted-command",
            },
        )

    send("UserPromptSubmit", "first")
    send("UserPromptSubmit", "first")
    send("UserPromptSubmit", "second")
    e.register(e.cwd, "demo")
    send("Stop", "first")
    send("Interrupt", "first")
    rows = board.project_tasks(e, [])
    assert [r["status"] for r in rows] == ["RUNNING", "COMPLETED"]
    assert "private-" not in json.dumps([rows, e.events()])
    assert "untrusted-command" not in json.dumps([rows, e.events()])
    with patch("worker.board.time.time", return_value=rows[0]["updated"] + 301):
        assert board.project_tasks(e, [])[0]["status"] == "STALE"
    send("Interrupt", "second")
    send("turn.started", "third")
    send("turn.failed", "third")
    assert [r["status"] for r in board.project_tasks(Engine(e.cfg, e.cwd), [])] == [
        "FAILED",
        "CANCELLED",
        "COMPLETED",
    ]
    with pytest.raises(ValueError):
        perform(
            e,
            Action(
                action="card_update",
                id=rows[0]["task_id"],
                version=1,
                card={"title": "fake"},
            ),
        )


def test_planning(e):
    pid = e.register(e.cwd)
    perform(e, Action(action="card_create", id=pid, card={"title": "local"}))
    assert e.register(e.cwd, "demo") == "demo"
    x = board.project_tasks(e, [])[0]
    assert x["project"] == "demo"
    update = Action(
        action="card_update",
        id=x["task_id"],
        version=1,
        card={
            "title": "edited",
            "status": "COMPLETED",
            "owner": "codex",
            "priority": 5,
        },
    )
    perform(e, update)
    with pytest.raises(ValueError):
        perform(e, update)
    assert not list(e.all())
    other = e.cwd.parent / "other"
    other.mkdir()
    watch = e.register(other, watch=True)
    for fields in [
        {"owner": "kimi"},
        {"parent_id": x["task_id"]},
        {"criteria": "api_key" + "=fake-test-data"},
    ]:
        with pytest.raises(ValueError):
            perform(
                e,
                Action(
                    action="card_create", id=watch, card={"title": "local", **fields}
                ),
            )
    assert len(board.project_tasks(e, [])) == 1
    perform(e, Action(action="archive", value=True, id="demo"))
    with pytest.raises(ValueError):
        perform(e, Action(action="card_create", id="demo", card={"title": "no"}))


def test_dispatch(e):
    e.register(e.cwd, "demo")
    perform(
        e,
        Action(
            action="card_create",
            id="demo",
            card={
                "title": "parent",
                "owner": "kimi",
                "status": "READY",
                "criteria": "verified",
                "priority": 4,
            },
        ),
    )
    x = board.project_tasks(e, [])[0]
    perform(
        e,
        Action(
            action="card_create",
            id="demo",
            card={"title": "child", "parent_id": x["task_id"]},
        ),
    )
    dispatch = Action(action="card_dispatch", id=x["task_id"], version=1)
    with patch.object(e, "start") as start:
        perform(e, dispatch)
        with pytest.raises(ValueError):
            perform(e, dispatch)
        assert start.call_count == 1
    task, child = board.project_tasks(e, [view(t) for t in e.all()])
    assert task["mode"] == "SAFE" and task["phase"] == "plan" and task["priority"] == 4
    assert task["status"] == "QUEUED" and child["parent_id"] == task["task_id"]
    with pytest.raises(ValueError):
        perform(
            e,
            Action(
                action="card_update",
                id=task["task_id"],
                version=1,
                card={"title": "fake", "status": "COMPLETED"},
            ),
        )
    with pytest.raises(ValueError):
        e.apply(task["task_id"], "a" * 64)


def test_separate_dependencies(e):
    second = e.cwd.parent / "more"
    second.mkdir()
    other = fixture(second)
    e.daemon = True
    e.cfg.allowed_projects["other"] = other.cfg.allowed_projects["demo"]
    with patch.object(e, "start"):
        first = e.submit(job())
        assert not e.submit(Job(project="other", task="do", criteria=["check"]))[
            "depends_on"
        ]
        assert e.submit(job())["depends_on"] == [first["task_id"]]


@run
async def test_card_permissions(e):
    app = app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        for role in ("read", "control"):
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            await c.get("/api/monitor")
            payload = {
                "action": "card_create",
                "id": "demo",
                "card": {"title": "<script>fake</script>"},
            }
            assert (await c.post("/api/control", json=payload)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "invalid"
            assert (await c.post("/api/control", json=payload)).status_code == (
                200 if role == "control" else 403
            )
        payload["card"]["status"] = "APPROVED"
        assert (await c.post("/api/control", json=payload)).status_code == 422
        assert len((await c.get("/api/monitor")).json()["tasks"]) == 1


def test_hook_scope(e):
    with patch("worker.observe.Path.home", return_value=e.cwd.parent):
        private = e.cwd.parent / ".private"
        (private / ".git").mkdir(parents=True)
        record(e, private, {"kind": "SessionStart", "session": "a"})
        assert not e.events()
        record(e, e.cwd, {"kind": "SubagentStart", "session": "a", "agent": "sub"})
        assert e.events()[-1]["event_type"] == "AGENT_STARTED"
        assert not board.project_tasks(e, [])


def test_replay_and_cleanup(e):
    e.register(e.cwd, "demo")
    a = Action(
        action="card_create",
        id="demo",
        request_id="c" * 32,
        card={
            "title": "source",
            "status": "READY",
            "criteria": "check",
            "owner": "kimi",
        },
    )
    perform(e, a)
    perform(e, a)
    (x,) = board.project_tasks(e, [])
    with patch.object(e, "start"):
        perform(e, Action(action="card_dispatch", id=x["task_id"], version=1))
        (t,) = e.all()
        e.cancel(t["task_id"])
        perform(e, Action(action="retry", id=t["task_id"]))
        second = e.get(t["task_id"])["retry_id"]
        e.cancel(second)
    with patch(
        "worker.engine.time.time",
        return_value=t["updated"] + 86400 * (e.cfg.workspace_retention + 1),
    ):
        e.cleanup(second)
    (receipt,) = board.project_tasks(e, [])
    assert receipt["source"] == "receipt" and receipt["task_id"] == second
    assert receipt["status"] == "CANCELLED" and receipt["title"] == "source"


@run
async def test_scan_button(e):
    from worker import center

    other = e.cwd.parent / "another"
    other.mkdir()
    with (
        patch.object(center, "load", return_value=e.cfg),
        patch.object(discovery, "discover", return_value=[other]),
    ):
        app = app_for(e, live=True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
            headers={"Origin": ORIGIN},
        ) as c:
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": "control"})
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
            assert len((await c.get("/api/monitor")).json()["projects"]) == 1
            for _ in range(2):
                assert (
                    await c.post("/api/control", json={"action": "rescan"})
                ).status_code == 200
                projects = (await c.get("/api/monitor")).json()["projects"]
                assert len(projects) == 2 and not projects[1]["allowed"]


def test_launch_from_plan_is_atomic_and_idempotent(e):
    e.register(e.cwd, "demo")
    a = Action(
        action="card_create",
        id="demo",
        request_id="a" * 32,
        card={"title": "Test", "criteria": "Test", "owner": "codex"},
    )
    perform(e, a)
    assert not e.all()
    key = "card-" + a.request_id
    launch = Action(
        action="card_launch",
        id=key,
        version=1,
        request_id="b" * 32,
        card={"title": "Test", "criteria": "Test", "owner": "auto", "status": "READY"},
    )
    with patch.object(e, "start") as start:
        with (
            patch.object(e, "save", side_effect=ValueError("test rollback")),
            pytest.raises(ValueError),
        ):
            perform(e, launch)
        assert board.lookup(e, key)["version"] == 1 and not e.all()
        perform(e, launch)
        perform(e, launch)
        assert start.call_count == 1 and board.lookup(e, key) is None
        assert e.all()[0]["phase"] == "plan"
        with pytest.raises(ValueError):
            perform(e, launch.model_copy(update={"request_id": "c" * 32}))
        fresh = launch.model_copy(
            update={"id": "demo", "version": 0, "request_id": "d" * 32}
        )
        perform(e, fresh)
        perform(e, fresh)
        assert start.call_count == 2

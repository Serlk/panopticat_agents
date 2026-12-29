"""Private history copies from disposable Git repositories, never from user data."""

import asyncio
import json
import shutil
import stat
import threading
from unittest.mock import patch

import httpx
import pytest

from worker import experience as ex
from worker import file_view, git_center, lab_replay, runtime, trees
from worker import lab_restore as restore
from worker.center import ORIGIN, app_for

from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, pages, run, submit


def commit(e):
    trees.git(e.cwd, "add", "-A")
    trees.git(
        e.cwd,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        "fixture update",
    )


def observe(e):
    e.register(e.cwd, "demo")
    repo = git_center.identify(e.cwd / ".git")
    binding = lab_replay.observation_binding(e, "demo", repo)
    assert binding
    e.emit(
        "HEAD_CHANGED",
        source="git",
        project="demo",
        payload={
            "repository_id": repo,
            "observation": True,
            "head": trees.head(e.cwd),
            "replay": {"binding": binding},
        },
    )
    return ex.snapshot(e, "demo")["timeline"][0]


def preview(row):
    assert row["restorable"]
    return restore.Preview(
        action="history_preview", event_id=row["id"], revision=row["revision"]
    )


def confirm(plan):
    return restore.Restore(
        action="history_restore",
        event_id=plan["event_id"],
        revision=plan["revision"],
        digest=plan["digest"],
        confirmed=True,
    )


async def issue(e, op):
    return await restore.run(e, "demo", op, lambda: None)


@run
async def test_real_history_evidence_and_scoped_integration(e):
    with patch.object(runtime, "invoke", fix):
        t = await submit(e, paths=["app.py"])
        key, revision = t["task_id"], t["result_revision"]
        await e.test(key)
        pages(e, key)
        e.approve(key, revision, "Disposable independent test")
        e.apply(key, revision)
        e.apply(key, revision, rollback=True)
    records = {x["event"]: x for x in ex.snapshot(e, "demo")["timeline"]}
    assert "restorable" not in records["REVIEW_APPROVED"]
    (e.cwd / "app.py").write_text("dirty")
    head = trees.head(e.cwd)
    for name, expected in [
        ("INTEGRATION_COMPLETED", "a+b"),
        ("INTEGRATION_ROLLED_BACK", "a-b"),
    ]:
        plan = await issue(e, preview(records[name]))
        saved = await issue(e, confirm(plan))
        folder = e.root / saved["location"]
        assert expected in (folder / "app.py").read_text()
        assert list(folder.iterdir()) == [folder / "app.py"]
        assert e.task(key)["approval"] == revision
    assert (e.cwd / "app.py").read_text() == "dirty" and trees.head(e.cwd) == head


@run
async def test_catalog_binding_and_legacy(e):
    e.register(e.cwd, "demo")
    _, git = file_view.project_git(e, "demo")
    key = "demo", git_center.identify(git.repo.common)
    catalog = git_center.Catalog(e)
    await catalog.snapshot(key, git.repo)
    initial = ex.snapshot(e, "demo")["timeline"][0]
    assert initial["event"] == "GIT_HEAD_OBSERVED"
    assert (await issue(e, preview(initial)))["files"] == 2
    await git_center.Catalog(e).snapshot(key, git.repo)
    assert ex.snapshot(e, "demo")["timeline"][0] == initial
    (e.cwd / "foo").write_text("new")
    commit(e)
    catalog.statuses.clear()
    await catalog.snapshot(key, git.repo)
    item = next(
        x for x in ex.snapshot(e, "demo")["timeline"] if x["event"] == "HEAD_CHANGED"
    )
    assert (await issue(e, preview(item)))["files"] == 3
    assert "replay" not in json.dumps(e.events())
    e.emit(
        "HEAD_CHANGED",
        source="git",
        project="demo",
        payload={
            "observation": True,
            "repository_id": key[1],
            "head": trees.head(e.cwd),
        },
    )
    old = ex.snapshot(e, "demo")["timeline"][0]
    assert "restorable" not in old
    with pytest.raises(ValueError):
        await issue(e, preview(item).model_copy(update={"event_id": old["id"]}))


@run
async def test_private_copy_dirty_files_and_filtered_blobs(e):
    (e.cwd / "copy").symlink_to("app.py")
    (e.cwd / "cmd").write_text("test")
    (e.cwd / "cmd").chmod(0o755)
    (e.cwd / "data").write_bytes(b"bad\0")
    (e.cwd / "secret.txt").write_text("private")
    (e.cwd / "keys.txt").write_text("password=" + "fake-secret-value")
    (e.cwd / "AGENTS.md").write_text("instructions")
    (e.cwd / "test_app.py").write_text("ignored")
    (e.cwd / ".hidden").write_text("hidden")
    (e.cwd / "docs").mkdir()
    (e.cwd / "docs/тест 1.md").write_text("safe")
    commit(e)
    e.cfg.allowed_projects["demo"].exclude.append("test_app.py")
    op = preview(observe(e))
    (e.cwd / "app.py").write_text("replacement")
    commit(e)
    (e.cwd / "app.py").write_text("unstaged")
    plan = await issue(e, op)
    assert plan["files"] == 2 and plan["omitted"] == 8
    assert not (e.root / restore.FOLDER).exists()
    save = confirm(plan)
    for bad in (
        {"digest": "0" * 64},
        {"confirmed": False},
        {"revision": trees.head(e.cwd)},
    ):
        with pytest.raises(ValueError):
            await issue(e, save.model_copy(update=bad))
    first = await issue(e, save)
    folder = e.root / first["location"]
    assert not first["existing"] and (await issue(e, save))["existing"]
    assert not folder.is_relative_to(e.cwd)
    assert (folder / "docs/тест 1.md").read_text() == "safe"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE((folder / "app.py").stat().st_mode) == 0o600
    assert "a-b" in (folder / "app.py").read_text()
    assert (e.cwd / "app.py").read_text() == "unstaged"
    assert "secret" not in (folder.parent / "manifest.json").read_text()
    assert "private" not in json.dumps(e.events())
    (folder / "app.py").write_text("changed")
    with pytest.raises(ValueError):
        await issue(e, save)
    assert (folder / "app.py").read_text() == "changed"


@run
async def test_scope_and_revocation(e):
    op = preview(observe(e))
    save = confirm(await issue(e, op))
    with pytest.raises(ValueError):
        await restore.run(e, "other", save, lambda: None)

    def revoke():
        e.cfg.allowed_projects["demo"].exclude.append("app.py")

    with pytest.raises(ValueError):
        await restore.run(e, "demo", save, revoke)
    with pytest.raises(ValueError):
        await issue(e, op)
    e.cfg.allowed_projects["demo"].exclude.pop()
    (e.cwd / ".git").rename(e.cwd.parent / "prior")
    shutil.copytree(e.cwd.parent / "prior", e.cwd / ".git")
    with pytest.raises(ValueError):
        await issue(e, save)
    assert not (e.root / restore.FOLDER).exists()


@run
async def test_no_link_export_or_unbounded_writes(e):
    op = preview(observe(e))
    save = confirm(await issue(e, op))
    parent = e.root / restore.FOLDER
    parent.symlink_to(e.cwd)
    with pytest.raises(ValueError):
        await issue(e, save)
    assert not (e.cwd / save.digest).exists()
    parent.unlink()
    with patch.object(restore, "MAX_NODES", 2), pytest.raises(ValueError):
        await issue(e, op)
    with patch.object(restore, "MAX_FILES", 1), pytest.raises(ValueError):
        await issue(e, save)
    parent.mkdir(0o700)
    (parent / "prior").mkdir()
    with patch.object(restore, "MAX_COPIES", 1), pytest.raises(ValueError):
        await issue(e, save)
    with e.lock("history-restore"), pytest.raises(ValueError):
        await issue(e, save)
    attempts = []

    def revoked_before_rename():
        attempts.append(1)
        if len(attempts) == 2:
            raise ValueError("revoked")

    with pytest.raises(ValueError, match="revoked"):
        await restore.run(e, "demo", save, revoked_before_rename)
    assert list(parent.iterdir()) == [parent / "prior"]


@run
async def test_control_only_csrf_and_no_client_paths(e):
    op = preview(observe(e)).model_dump()
    url = "/api/lab/demo"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
    ) as client:
        for role in ("read", "control"):
            client.cookies.clear()
            session = (await client.post("/api/session", json={})).json()
            e.pair({"code": session["code"], "role": role})
            assert (await client.post(url, json=op)).status_code == 403
            if role == "read":
                continue
            client.headers["x-csrf"] = (
                await client.post("/api/session", json={})
            ).json()["csrf"]
            for extra in (
                {"path": "../foo"},
                {"revision": "HEAD"},
                {"event_id": True},
                {"action": "history_restore"},
            ):
                assert (await client.post(url, json=op | extra)).status_code == 409
            data = (await client.post(url, json=op)).json()
            out = await client.post(url, json=confirm(data).model_dump())
            assert out.status_code == 200 and str(e.root) not in out.text
            assert out.json()["location"].startswith(restore.FOLDER + "/")


@run
async def test_cancel_keeps_lock_and_discards_temporary_copy(e):
    op = preview(observe(e))
    save = confirm(await issue(e, op))
    wait = threading.Event()
    entered = threading.Event()
    stage = restore.stage

    def hold(*args):
        tmp = stage(*args)
        entered.set()
        assert wait.wait(5)
        return tmp

    with patch.object(restore, "stage", hold):
        request = asyncio.create_task(issue(e, save))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            request.cancel()
            await asyncio.sleep(0)
            request.cancel()
            await asyncio.sleep(0)
            with pytest.raises(ValueError, match="busy"):
                await issue(e, op)
        finally:
            wait.set()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert not list((e.root / restore.FOLDER).iterdir())
    assert (await issue(e, save))["files"] == 2

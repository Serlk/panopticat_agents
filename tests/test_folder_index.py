"""Private folder source. No network or provider activity."""

import os
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi import FastAPI

from worker import (
    atlas,
    cloud,
    file_view,
    local_order,
    memory,
    rag,
    registry,
    semantic,
    usage,
    vector_map,
)
from worker import folder_index as folders
from worker import knowledge_socket as ks
from worker.center import ORIGIN, Access
from worker.engine import Engine

from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def setup(e, name="fieldwork"):
    root = e.cwd.parent / name
    root.mkdir()
    pid = e.register(root, watch=True)
    (root / "guide.md").write_text("# Тормоза\nТормозная система: давление.")
    (root / "pump.py").write_text("def cylinder_pressure(): return 42")
    return root, pid


def enable(e, pid):
    s = folders.inspect(e, pid)
    assert s["state"] == "OFF"
    return folders.change(e, pid, folders.Change(action="enable", token=s["token"]))


@pytest.fixture(autouse=True)
def local_home(e, monkeypatch):
    monkeypatch.setattr(cloud, "home", lambda: e.cwd.parent)
    e.daemon = True
    e.cfg.local_order = True


@host
@run
async def test_incremental_snapshot_and_revocation(e):
    root, pid = setup(e)
    ns = folders.key(pid)
    req = memory.Search(query="cylinder_pressure", semantic=False)
    assert not registry.permit(e, pid) and pid not in ks.projects(e)
    with pytest.raises(ValueError):
        await memory.search(e, pid, req)
    grant = enable(e, pid)
    assert not registry.permit(e, pid) and pid in ks.projects(e)
    with pytest.raises(ValueError):
        await memory.search(e, pid, req, client=True)
    with pytest.raises(ValueError):
        await memory.search(e, ns, req)
    with pytest.raises(ValueError):
        await semantic.inspect(e, pid, semantic.Inspect(), client=True)
    assert await atlas.sweep(e) == ns
    result = await memory.search(e, pid, req)
    assert result["project"] == pid and result["source_kind"] == "folder"
    hit = result["untrusted_matches"][0]
    assert hit["path"] == "pump.py" and len(hit["local_digest"]) == 64
    status = await semantic.inspect(e, pid, semantic.Inspect())
    assert status["index"]["files"] == 2
    measured = usage.rag_report(e, [])
    assert [(r["project"], r["source_kind"], r["units"]) for r in measured] == [
        (pid, "folder", status["index"]["chunks"])
    ]
    assert not e.db.execute(
        "SELECT 1 FROM rag_units WHERE project=?", (pid,)
    ).fetchone()
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", fake),
        patch.object(rag, "generate", side_effect=AssertionError),
    ):
        assert await atlas.fill(e, ns) > 0
        view = await vector_map.view(e, pid, "тормоз")
        assert view["project"] == pid and view["status"] == "OK" and view["total"] >= 2
        args = {
            "project": pid,
            "query": "тормоз",
            "semantic": True,
            "working": False,
            "generate": True,
        }
        for working in [False, True]:
            out = await ks.answer(
                e,
                {
                    "version": 1,
                    "search": args | {"working": working, "generate": not working},
                },
            )
            assert (
                out["route"]["strata"] == "SKIPPED"
                and out["hits"][0]["path"] == "guide.md"
            )
    other = Engine(e.cfg, e.cwd)
    assert folders.available(other, pid)
    other.db.close()
    f = root / "pump.py"
    st = f.stat()
    f.write_text(f.read_text().replace("42", "43"))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (await vector_map.view(e, pid, ""))["status"] == "PENDING"
    assert await atlas.refresh(e, ns) == 1
    assert e.db.execute(
        "SELECT vector FROM rag_units WHERE path='guide.md'"
    ).fetchone()[0]
    assert (
        e.db.execute("SELECT vector FROM rag_units WHERE path='pump.py'").fetchone()[0]
        is None
    )
    changed = await memory.search(e, pid, req)
    assert changed["revision"] != result["revision"]
    assert changed["untrusted_matches"][0]["local_digest"] != hit["local_digest"]
    f.unlink()
    await atlas.refresh(e, ns)
    assert not e.db.execute("SELECT 1 FROM rag_units WHERE path='pump.py'").fetchone()
    folders.change(e, pid, folders.Change(action="disable", token=grant["token"]))
    assert not e.db.execute(
        "SELECT 1 FROM rag_projects WHERE project=?", (ns,)
    ).fetchone()
    assert pid not in ks.projects(e)
    with pytest.raises(ValueError):
        await memory.search(e, pid, req)


def test_scope_and_exclusions(e):
    root, pid = setup(e)
    outside = e.cwd.parent / "outside.md"
    outside.write_text("outside")
    (root / "soft.md").symlink_to(outside)
    (root / "hard.md").hardlink_to(outside)
    (root / "hidden").symlink_to(e.cwd)
    os.mkfifo(root / "pipe.md")
    for name in (
        "id.key",
        "AGENTS.md",
        "SKILL.md",
        "private.json",
        "secret.py",
        ".env",
        "report.log",
        "credentials.md",
        "test.py",
        ".ssh.md",
        "image.png",
    ):
        (root / name).write_text(
            "password=synthetic-fixture" if name == "test.py" else "excluded"
        )
    for name in (
        "embedded",
        "registered",
        "manifest",
        ".gitignored",
        "build",
        "vendor",
    ):
        d = root / name
        d.mkdir()
        (d / "readme.md").write_text("internal")
    (root / "embedded" / ".git").symlink_to(root / "missing")
    e.register(root / "registered", watch=True)
    (root / "manifest" / ".panopticat.toml").touch()
    enable(e, pid)
    snap = folders.resolve(e, pid)[2]
    opened = []
    original = os.open

    def track(name, *a, **kw):
        opened.append(name)
        return original(name, *a, **kw)

    with patch.object(os, "open", track):
        snap.head()
    assert set(snap.files) == {"guide.md", "pump.py"}
    assert "id.key" not in opened and "private.json" not in opened
    for bound in ["MAX_BYTES", "MAX_ENTRIES", "MAX_FILES"]:
        with patch.object(folders, bound, 1):
            limited = folders.resolve(e, pid)[2]
            limited.head()
            assert limited.skipped and len(limited.files) <= 1
    (root / ".git").mkdir()
    assert not folders.available(e, pid)
    (root / ".git").rmdir()
    root.rename(root.with_name("old"))
    root.mkdir()
    assert not folders.available(e, pid)
    assert folders.inspect(e, pid)["state"] == "STALE"


@host
@run
async def test_revoke_or_edit_during_query(e):
    for case in ["revoke", "edit", "child", "pause"]:
        root, pid = setup(e, case)
        grant = enable(e, pid)

        def race(case=case, pid=pid, root=root, grant=grant):
            if case == "revoke":
                folders.change(
                    e, pid, folders.Change(action="disable", token=grant["token"])
                )
            elif case == "edit":
                (root / "guide.md").write_text("another value")
            elif case == "child":
                d = root / "child"
                d.mkdir()
                e.register(d, watch=True)
            else:
                e.db.execute("UPDATE registry SET archived=1 WHERE id=?", (pid,))
            return []

        async def changed(*args, **kwargs):
            race()
            return await fake(args[1])

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "leased_embed", changed),
            pytest.raises(ValueError),
        ):
            await memory.search(e, pid, memory.Search(query="тормоз"))
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not getattr(e, "query_vectors", {})


@host
@run
async def test_api_control_and_project_boundary(e):
    root, pid = setup(e)
    other, b = setup(e, "B")
    (other / "pump.py").write_text("def outside_code(): return 0")
    enable(e, b)
    app = FastAPI()
    auth = Access()
    folders.mount(app, e, auth, lambda: None, Mock())
    file_view.mount(app, e, auth, lambda: None)
    memory.mount(app, e, auth, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as c:
        url = "/api/folder-index/" + pid
        assert (await c.post(url, json={"action": "inspect"})).status_code == 401
        for role in ["read", "control"]:
            cookie = auth.new()
            auth.pair({"code": auth.sessions[cookie]["code"], "role": role})
            c.cookies.set("pc_session", cookie)
            assert (await c.post(url, json={"action": "inspect"})).status_code == 403
            headers = {"X-CSRF": auth.sessions[cookie]["csrf"]}
            r = await c.post(url, json={"action": "inspect"}, headers=headers)
            if role == "read":
                assert r.status_code == 403
        assert r.status_code == 200
        assert (
            await c.post(
                url, json={"action": "enable", "token": "0" * 64}, headers=headers
            )
        ).status_code == 409
        assert (
            await c.post(
                url,
                json={"action": "enable", "token": r.json()["token"]},
                headers=headers,
            )
        ).status_code == 200
        resp = await c.post(
            "/api/memory/" + pid,
            json={"query": "cylinder_pressure", "semantic": False},
            headers=headers,
        )
        assert resp.status_code == 200 and "outside_code" not in resp.text
        rev = resp.json()["revision"]
        for target, path, ok in [
            (pid, "pump.py", True),
            (pid, "../outside", False),
            (b, "pump.py", False),
            (pid, ".env", False),
        ]:
            view = await c.get(
                "/api/project-files/" + target, params={"revision": rev, "path": path}
            )
            assert view.status_code == (200 if ok else 409)
        original = atlas.validate

        async def expire(*args):
            await original(*args)
            auth.sessions[cookie]["role"] = "read"

        with patch.object(atlas, "validate", expire):
            assert (
                await c.get(
                    "/api/project-files/" + pid,
                    params={"revision": rev, "path": "pump.py"},
                )
            ).status_code == 403
        auth.sessions[cookie]["role"] = "control"
        (root / "pump.py").unlink()
        assert (
            await c.get(
                "/api/project-files/" + pid, params={"path": "pump.py", "revision": rev}
            )
        ).status_code == 409


@host
@run
async def test_optional_knowledge_and_alias(e):
    d, pid = setup(e)
    hidden = d / ".engineering"
    hidden.mkdir()
    for name in ["notes.md", "SKILL.md", "private.py", "account.json", ".hidden.md"]:
        (hidden / name).write_text("PrivateScopeKnowledge")
    assert not list(ks.projects(e))
    initial = folders.inspect(e, pid)
    grant = enable(e, pid)
    snap = folders.resolve(e, pid)[2]
    snap.head()
    assert not any(n.startswith(".") for n in snap.files)
    folders.change(e, pid, folders.Change(action="disable", token=grant["token"]))
    with pytest.raises(ValueError):
        folders.change(e, pid, folders.Change(action="enable", token=initial["token"]))
    folders.change(
        e,
        pid,
        folders.Change(
            action="enable", token=folders.inspect(e, pid)["token"], engineering=True
        ),
    )
    snap = folders.resolve(e, pid)[2]
    snap.head()
    assert [n for n in snap.files if n.startswith(".")] == [".engineering/notes.md"]
    assert await atlas.sweep(e) == folders.key(pid)
    assert e.db.execute(
        "SELECT 1 FROM rag_units WHERE path='.engineering/notes.md'"
    ).fetchone()
    req = {
        "version": 1,
        "search": {
            "project": "fieldwork",
            "working": False,
            "semantic": False,
            "query": "PrivateScopeKnowledge",
        },
    }
    r = await ks.answer(e, req)
    assert r["hits"][0]["path"] == ".engineering/notes.md"
    duplicate = d.parent / "another" / d.name
    duplicate.mkdir(parents=True)
    e.register(duplicate, watch=True)
    assert "fieldwork" not in set(ks.projects(e))
    with pytest.raises(ValueError):
        await ks.answer(e, req)

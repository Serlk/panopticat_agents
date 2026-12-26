"""Git preview route exercised with a synthetic repository and loopback sessions."""

from unittest.mock import patch

import httpx
from fastapi import FastAPI

from worker import file_view, trees
from worker.center import ORIGIN, Access
from worker.store import move

from .test_system import e as e  # noqa: PLC0414
from .test_system import host, job, run


def commit(root):
    trees.git(root, "add", ".")
    trees.git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@localhost",
        "commit",
        "-qm",
        "Preview fixture",
    )


@host
@run
async def test_file_preview_is_pinned_and_filtered(e):
    root = e.cwd
    (root / "plain.txt").write_text("<script>fixture</script>\n", encoding="utf-8")
    (root / "fake.txt").write_text("password=fixture-secret-word")
    (root / ".env.example").write_text("synthetic")
    (root / "AGENTS.md").write_text("fixture")
    (root / "deny.txt").write_text("omitted")
    (root / "linked.txt").symlink_to("plain.txt")
    (root / "binary.dat").write_bytes(b"fixture\0")
    (root / "large.txt").write_bytes(b"a" * (file_view.PREVIEW + 1))
    (root / "space ü.txt").touch()
    for i in range(file_view.PAGE + 1):
        (root / f"page-{i:02}.txt").touch()
    commit(root)
    (root / "untracked.txt").touch()
    (root / "plain.txt").write_text("working copy only")
    e.cfg.allowed_projects["demo"].exclude = ["deny.txt"]
    e.register(root, "demo")

    access = Access()
    app = FastAPI()
    file_view.mount(app, e, access, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        endpoint = "/api/project-files/demo"
        assert (await client.get(endpoint)).status_code == 401
        cookie = access.new()
        access.pair({"code": access.sessions[cookie]["code"], "role": "read"})
        client.cookies.set("pc_session", cookie)
        assert (await client.get("/api/project-files/unknown")).status_code == 409
        listing = await client.get(endpoint, params={"q": "page-"})
        page = listing.json()
        assert listing.headers["Cache-Control"] == "no-store"
        assert len(page["files"]) == file_view.PAGE
        assert page["next_offset"] == file_view.PAGE
        last = await client.get(
            endpoint, params={"q": "page-", "offset": page["next_offset"]}
        )
        assert last.json()["next_offset"] is None
        assert len(last.json()["files"]) == 1
        revision = page["revision"]

        async def preview(path, ref=revision):
            return await client.get(endpoint, params={"path": path, "revision": ref})

        assert (await preview("plain.txt")).status_code == 403
        client.cookies.set("pc_session", access.desktop_session()["cookie"])
        assert (await preview("plain.txt")).json()[
            "content"
        ] == "<script>fixture</script>\n"
        assert (await preview("space ü.txt")).json()["content"] == ""
        assert (await preview("plain.txt", "HEAD")).json()["status"] == "STALE"
        assert (await preview("large.txt")).json()["status"] == "TOO_LARGE"
        assert (await preview("binary.dat")).json()["status"] == "BINARY"
        for name in (
            "../plain.txt",
            "/etc/passwd",
            ":(glob)*",
            "linked.txt",
            ".env.example",
            "AGENTS.md",
            "fake.txt",
            "deny.txt",
            "untracked.txt",
        ):
            result = (await preview(name)).json()
            assert result["status"] == "UNAVAILABLE"
            assert "content" not in result
        for match in ("linked", ".env", "agents.md", "deny", "untracked"):
            hidden = await client.get(endpoint, params={"q": match})
            assert not hidden.json()["files"]
        commit(root)
        assert (await preview("plain.txt")).json()["status"] == "STALE"
        stale = await client.get(
            endpoint, params={"revision": revision, "offset": file_view.PAGE}
        )
        assert stale.json()["status"] == "STALE" and "files" not in stale.json()


def test_vehicledemo_asset_and_map_exclusions():
    for path in ("game/assets/test.glb", "docs/engine/map.json", "docs/ENGINE_MAP.md"):
        assert not file_view.permitted(path, [], vehicledemo=True)
        assert file_view.permitted(path, [], vehicledemo=False)
    assert file_view.permitted("game/engine.c", [], vehicledemo=True)


@host
@run
async def test_task_result_only_previews_changed_snapshot_text(e):
    root = e.cwd
    (root / "app.py").write_text("previous source\n")
    (root / "obsolete.md").write_text("deleted file\n")
    (root / "reference.txt").write_text("unchanged\n")
    commit(root)
    with patch.object(e, "start"):
        task_id = e.submit(job())["task_id"]
    task = e.task(task_id)
    base, _ = await e.prepare(task)
    result = {
        **base,
        "app.py": trees.encode(b"candidate source\n"),
        "PROJECT_OVERVIEW.md": trees.encode(b"# Report\n<script>fixture</script>\n"),
        "large.md": trees.encode(b"x" * (file_view.PREVIEW + 1)),
        "model.bin": trees.encode(b"\0fixture"),
    }
    del result["obsolete.md"]
    move(task, "RUNNING")
    e.checkpoint(task, result)
    move(task, "COMPLETED")
    move(task, "REVIEW_PENDING")
    e.save(task)
    revision = task["result_revision"]
    (root / "PROJECT_OVERVIEW.md").symlink_to("/this-must-not-be-followed")
    baseline = e.get(task_id)

    access = Access()
    app = FastAPI()
    file_view.mount(app, e, access, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        endpoint = f"/api/result-files/demo/{task_id}"

        async def preview(path, ref=revision):
            return await client.get(endpoint, params={"path": path, "revision": ref})

        assert (await preview("PROJECT_OVERVIEW.md")).status_code == 401
        cookie = access.new()
        access.pair({"code": access.sessions[cookie]["code"], "role": "read"})
        client.cookies.set("pc_session", cookie)
        assert (await preview("PROJECT_OVERVIEW.md")).status_code == 403
        client.cookies.set("pc_session", access.desktop_session()["cookie"])
        created = await preview("PROJECT_OVERVIEW.md")
        assert created.headers["Cache-Control"] == "no-store"
        assert created.json() == {
            "revision": revision,
            "status": "TEXT",
            "change": "created",
            "size": len(b"# Report\n<script>fixture</script>\n"),
            "content": "# Report\n<script>fixture</script>\n",
        }
        modified = (await preview("app.py")).json()
        assert modified["change"] == "modified"
        assert modified["content"] == "candidate source\n"
        deleted = (await preview("obsolete.md")).json()
        assert deleted["change"] == "deleted"
        assert deleted["content"] == "deleted file\n"
        assert (await preview("large.md")).json()["status"] == "TOO_LARGE"
        assert (await preview("model.bin")).json()["status"] == "BINARY"
        assert (await preview("app.py", "0" * 64)).json()["status"] == "STALE"
        for path in ("reference.txt", "missing.md", "../app.py", "/etc/passwd"):
            unavailable = (await preview(path)).json()
            assert unavailable["status"] == "UNAVAILABLE"
            assert "content" not in unavailable
        assert (
            await client.get(
                f"/api/result-files/other/{task_id}",
                params={"path": "app.py", "revision": revision},
            )
        ).status_code == 409
        assert e.get(task_id) == baseline
        # The result preview has its own filters even if a different writer
        # produced a saved snapshot without calling checkpoint().
        result.update(
            {
                "auth.json": trees.encode(b"fixture"),
                "secret-value.md": trees.encode(b"fixture"),
                "unsafe.md": trees.encode(b"password=synthetic-fixture"),
                "link.md": trees.encode(b"app.py", "120000"),
            }
        )
        task["result_revision"] = trees.digest(result)
        (e.folder(task_id) / (task["result_revision"] + ".json")).write_bytes(
            trees.pack(result)
        )
        e.save(task)
        assert (await preview("app.py")).json()["status"] == "STALE"
        for path in ("auth.json", "secret-value.md", "unsafe.md", "link.md"):
            unavailable = (await preview(path, task["result_revision"])).json()
            assert unavailable["status"] == "UNAVAILABLE"
            assert "content" not in unavailable
        e.cfg.allowed_projects.clear()
        assert (await preview("app.py", task["result_revision"])).status_code == 409

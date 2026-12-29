"""Private temporary Git repositories and SQLite. No worker network or real credentials."""

import asyncio
import hashlib
import os
import sqlite3
import time
from unittest.mock import patch

import pytest

from worker import center, runtime, trees
from worker import task_outputs as outputs
from worker.engine import Engine
from worker.server import build

from .test_monitor_history import paired
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


async def edit(
    e, text="Привет\n<script>inert</script>\npassword=synthetic\n/home/sample/file"
):
    async def command(*args):
        await args[-1]("edit")
        return "s", {"summary": "result"}, 1

    configure(e, Fake("kimi", command), Fake("codex"))

    async def offline(cfg, files, **kw):
        return (
            files | {"extra.py": trees.encode(b"a=1")},
            {},
            {"code": 0, "output": text},
        )

    with patch.object(runtime, "offline", offline):
        t = await submit(e, provider="kimi")
    assert t["status"] == "REVIEW_PENDING"
    return t["task_id"]


async def check(e, i, text, code=0):
    with patch.object(runtime, "offline", return_value=(code, text)):
        return await e.test(i)


def blob(e, i):
    sha = e.task(i)["outputs_v1"]["items"]["c0"]["sha256"]
    return e.folder(i) / f"out-{sha}.txt"


@run
async def test_history_and_clients(e):
    i = await edit(e)
    t = e.task(i)
    assert t["artifact_count"] == 1 and not (e.folder(i) / "artifact-0.txt").exists()
    assert "synthetic" not in blob(e, i).read_text()
    m = build(e)
    assert (await m.call_tool("kimi_logs", {"task_id": i}))[1]["status"] == "NO_TESTS"
    first = (await m.call_tool("kimi_artifact", {"task_id": i, "index": 0, "size": 3}))[
        1
    ]
    assert first["untrusted"] == "При" and first["next_offset"] == 3
    a = first["artifact"]
    assert a["source"] == "kimi" and a["attempt"] == 1 and a["before"] == t["base_hash"]
    assert (
        a["revision"] == t["result_revision"]
        and a["base_revision"] == t["base_revision"]
    )
    assert a["sha256"] == hashlib.sha256(blob(e, i).read_bytes()).hexdigest()
    assert a["bytes"] == blob(e, i).stat().st_size
    await check(e, i, "first", 1)
    await check(e, i, "second")
    await check(e, i, "second")
    assert len(list(e.folder(i).glob("out-*.txt"))) == 3
    assert not (e.folder(i) / "check.log").exists()
    assert e.task(i)["status"] == "REVIEW_PENDING" and not e.task(i).get("approval")
    old = (await m.call_tool("kimi_logs", {"task_id": i, "check": 1}))[1]
    assert old["untrusted_log"] == "first" and old["artifact"]["exit"] == 1
    assert "command" not in old["artifact"]
    async with paired(e, center.app_for(e), "read") as c:
        url = "/api/output/" + i
        page = (await c.get(url + "?index=0&offset=3")).json()
        assert page["status"] == "VERIFIED" and page["output"].startswith("вет")
        assert "synthetic" not in page["output"] and "~/file" in page["output"]
        assert page["artifact"] == a
        assert (await c.get(url + "?check=1")).json()["output"] == "first"
        assert (await c.get(url)).json()["artifact"]["number"] == 3
        for bad in (
            "?check=0",
            "?check=4",
            "?index=0&check=1",
            "?index=1",
            "?offset=-1",
        ):
            assert (await c.get(url + bad)).status_code == 404
        e.cfg.allowed_projects["demo"].exclude.append("more/")
        assert (await c.get(url)).status_code == 404


@run
async def test_failed_publication_never_replaces_log(e):
    i = await edit(e)
    await check(e, i, "A")
    e.db.execute("""CREATE TEMP TRIGGER fail_log BEFORE INSERT ON jobs
       WHEN json_array_length(NEW.body,'$.tests')>1 BEGIN SELECT RAISE(ABORT,'rollback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="rollback"):
        await check(e, i, "B")
    other = Engine(e.cfg, e.cwd, existing=True)
    assert outputs.read(other, i)["output"] == "A" and not other.task(i)["tested"]
    assert len(other.task(i)["tests"]) == 1
    with pytest.raises(ValueError):
        outputs.read(other, i, check=2)
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='TEST_COMPLETED'"
        ).fetchone()[0]
        == 1
    )
    other.db.close()


@pytest.mark.parametrize(
    "attack", ["tail", "oversize", "hard", "symbolic", "folder", "fifo", "absent"]
)
def test_verify_before_paging(e, attack):
    i = asyncio.run(edit(e, "a" * 9000))
    path = blob(e, i)
    assert outputs.read(e, i, 0, size=1)["output"] == "a"
    if attack == "tail":
        path.write_text("a" * 8999 + "!")
    elif attack == "oversize":
        path.write_bytes(b"x" * (outputs.LIMIT + 1))
    elif attack == "hard":
        os.link(path, path.with_suffix(".other"))
    elif attack == "folder":
        other = e.root / "elsewhere"
        path.parent.rename(other)
        path.parent.symlink_to(other)
    else:
        path.unlink()
        if attack == "symbolic":
            path.symlink_to(e.cwd / "app.py")
        if attack == "fifo":
            os.mkfifo(path)
    r = outputs.read(e, i, 0, size=1)
    assert r["status"] == ("MISSING" if attack == "absent" else "INVALID")
    assert not r["output"] and r["next_offset"] is None


@run
async def test_legacy_and_binding(e):
    i = await edit(e, "")
    assert outputs.read(e, i, 0)["status"] == "VERIFIED"
    await check(e, i, "old")
    t = e.task(i)
    t.pop("outputs_v1")
    e.save(t)
    (e.folder(i) / "check.log").write_text("legacy token=synthetic")
    (e.folder(i) / "artifact-0.txt").write_text("old")
    await check(e, i, "new")
    assert outputs.read(e, i, check=1)["status"] == "LEGACY_UNVERIFIED"
    assert outputs.read(e, i, check=1)["output"] == "legacy [redacted]"
    assert outputs.read(e, i, 0)["status"] == "LEGACY_UNVERIFIED"
    assert outputs.read(e, i)["output"] == "new"
    t = e.task(i)
    t["tests"][-1]["exit"] = 1
    e.save(t)
    with pytest.raises(ValueError, match="mismatch"):
        outputs.read(e, i)
    del t["outputs_v1"]["items"]["t2"]
    e.save(t)
    with pytest.raises(ValueError, match="not retained"):
        outputs.read(e, i)


@run
async def test_receipt_identity_and_rebase(e):
    i = await edit(e)
    t = e.task(i)
    t["base_revision"] = "a" * 40
    e.save(t)
    assert outputs.read(e, i, 0)["artifact"]["base_revision"] != t["base_revision"]
    t["created"] += 1
    e.save(t)
    with pytest.raises(ValueError, match="receipt"):
        outputs.read(e, i, 0)
    t["history_binding"] = "wrong"
    e.save(t)
    with pytest.raises(ValueError, match="scope"):
        outputs.read(e, i, 0)


@run
async def test_retention_repeated_blobs_and_live_protection(e):
    i = await edit(e, "same")
    p = blob(e, i)
    now = time.time()
    old = now - 86400 * (e.cfg.log_retention + 1)
    t = e.task(i)
    t["outputs_v1"] = outputs.manifest({})
    t["artifact_count"] = 0
    outputs.publish(
        t,
        outputs.stage(e, i, "same"),
        check=False,
        before=t["base_hash"],
        code=0,
        at=old,
    )
    t["artifact_count"] = 1
    e.save(t)
    os.utime(p, (old, old))
    assert outputs.read(e, i, 0)["status"] == "EXPIRED" and p.exists()
    for state in (
        "REVIEW_PENDING",
        "APPROVED",
        "WAITING_FOR_PROVIDER",
        "RUNNING",
        "FAILED",
    ):
        t["status"] = state
        e.save(t)
        outputs.collect(e, i)
        assert p.exists()
    t["status"] = "REVIEW_PENDING"
    e.save(t)
    await check(e, i, "same")
    t = e.task(i)
    t["status"] = "REJECTED"
    e.save(t)
    outputs.collect(e, i)
    assert outputs.read(e, i)["output"] == "same" and p.exists()
    stray = e.folder(i) / "artifact-note.txt"
    stray.write_text("keep")
    os.utime(stray, (old, old))
    with patch.object(
        outputs.time, "time", return_value=now + 86400 * (e.cfg.log_retention + 1)
    ):
        with e.lock(i), pytest.raises(ValueError, match="busy"):
            outputs.collect(e, i)
        assert p.exists()
        outputs.collect(e, i)
        assert not p.exists() and stray.exists()


@run
async def test_restart_after_failed_rename_and_orphan(e):
    i = await edit(e)
    with (
        patch.object(outputs.os, "replace", side_effect=OSError("interrupted")),
        pytest.raises(OSError),
    ):
        outputs.stage(e, i, "repeat")
    assert not list(e.folder(i).glob(".output-*"))
    orphan = e.folder(i) / (".output-" + "a" * 32)
    orphan.write_text("partial")
    os.utime(orphan, (1, 1))
    other = Engine(e.cfg, e.cwd, existing=True)
    await check(other, i, "repeat")
    assert outputs.read(other, i)["output"] == "repeat"
    t = other.task(i)
    t["status"] = "REJECTED"
    other.save(t)
    outputs.collect(other, i)
    assert not orphan.exists() and outputs.read(other, i)["output"] == "repeat"
    other.db.close()


@run
async def test_legacy_check_after_downgrade(e):
    i = await edit(e)
    await check(e, i, "before")
    t = e.task(i)
    t.pop("outputs_v1")
    e.save(t)
    await check(e, i, "new")
    t = e.task(i)
    t["tests"].append({**t["tests"][-1], "at": time.time()})
    e.save(t)
    (e.folder(i) / "check.log").write_text("from older writer")
    for n in (1, 3):
        with pytest.raises(ValueError, match="not retained"):
            outputs.read(e, i, check=n)
    assert outputs.read(e, i, check=2)["output"] == "new"


@run
async def test_restore_with_receipts_but_no_output_bodies(e):
    i = await edit(e)
    await check(e, i, "not archived")
    cfg = e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    cfg.state.mkdir(mode=0o700)
    with sqlite3.connect(cfg.state / "state.sqlite") as db:
        e.db.backup(db)
    restored = Engine(cfg, e.cwd, existing=True)
    restored.folder(i).mkdir(mode=0o700)
    for n in (-1, 0):
        page = outputs.read(restored, i, n)
        assert page["status"] == "MISSING" and not page["output"]
        assert page["artifact"] == outputs.read(e, i, n)["artifact"]
    restored.db.close()


@run
async def test_revoke_mid_read_and_corrupt_metadata(e):
    i = await edit(e)
    original = outputs._read

    def revoked(*args):
        data = original(*args)
        e.cfg.allowed_projects["demo"].exclude.append("more/")
        return data

    async with paired(e, center.app_for(e), "read") as c:
        with patch.object(outputs, "_read", revoked):
            response = await c.get("/api/output/" + i + "?index=0")
            assert response.status_code == 404 and "Привет" not in response.text
        e.cfg.allowed_projects["demo"].exclude.pop()
        t = e.task(i)
        t["outputs_v1"]["items"]["c0"]["source"] = "other"
        e.save(t)
        assert (await c.get("/api/output/" + i + "?index=0")).status_code == 404

"""Atlas lifecycle on disposable Git, real SQLite and controlled local vectors."""

import asyncio
import json
import sqlite3
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI

from worker import atlas, briefing, local_order, memory, vector_map
from worker import index_versions as iv
from worker.center import ORIGIN, Access
from worker.engine import Engine

from .test_atlas import setup
from .test_file_view import commit
from .test_memory import vector
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

PID = "demo"
CASES = [
    {"query": "arithmetic implementation", "path": "app.py"},
    {"query": "arithmetic test", "path": "test_app.py"},
]


async def encode(rows):
    return [vector("test" not in row["text"]) for row in rows]


async def control(e, action, **kw):
    epoch, _ = iv.alias(e.db, PID)
    t = iv.trial(e.db, PID) or {}
    op = {
        "action": action,
        "id": t.get("id"),
        "epoch": epoch,
        "revision": memory.head(memory.scope(e, PID, False)[2]),
        "receipt": t.get("receipt"),
        "confirmed": True,
    }
    if action == "evaluate":
        op["cases"] = CASES
    await iv.perform(e, PID, iv.Control.model_validate(op | kw), lambda: None)


async def init(e):
    setup(e)
    await atlas.refresh(e, PID)
    e.db.execute("UPDATE rag_units SET vector=? WHERE path='app.py'", (vector(),))


def live(e):
    return [
        tuple(row)
        for row in e.db.execute(
            "SELECT rowid,vector FROM rag_units WHERE project='demo' ORDER BY rowid"
        )
    ]


async def candidate(e):
    await init(e)
    await control(e, "extend")
    while iv.trial(e.db, PID)["state"] == "BUILDING":
        assert await atlas.fill(e, PID)
    await control(e, "evaluate")
    assert json.loads(iv.trial(e.db, PID)["assessment"])["improved"]


@host
@run
async def test_live_build_preview_switch_restart_rollback(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await init(e)
        before = live(e)
        assert any(not v for _, v in before)
        await control(e, "extend")
        trial = iv.trial(e.db, PID)
        assert trial["state"] == "BUILDING" and live(e) == before
        with pytest.raises(ValueError):
            await control(e, "activate")
        assert await atlas.fill(e, PID)
        assert live(e) == before
        base = await vector_map.view(e, PID, "")
        other = await vector_map.view(e, PID, "", trial["id"])
        assert other["total"] == other["encoded"] > base["encoded"]
        assert other["active"] == base["generation"] == "original"
        assert other["generation"] == trial["id"]
        assert any(not r["vector"] for r in briefing.stored(e, PID))
        await control(e, "evaluate")
        t = iv.trial(e.db, PID)
        assert json.loads(t["assessment"])["candidate"]["mrr"] == 1
        for changes in (
            {"receipt": "0" * 64},
            {"epoch": 0},
            {"confirmed": False},
            {"id": "0" * 32},
        ):
            with pytest.raises(ValueError):
                await control(e, "activate", **changes)
        await control(e, "activate")
        assert all(r["vector"] for r in briefing.stored(e, PID))
        assert [x[0] for x in live(e)] == [x[0] for x in before]
        assert iv.alias(e.db, PID) == (2, t["id"])
        previous = await vector_map.view(e, PID, "", "original")
        assert previous["encoded"] == base["encoded"]
        again = Engine(e.cfg, e.cwd)
        again.daemon = True
        assert iv.alias(again.db, PID) == (2, t["id"])
        with pytest.raises(ValueError):
            await control(again, "retire", receipt=None)
        await control(again, "rollback")
        assert live(e) == before and iv.alias(e.db, PID) == (3, "original")
        assert "arithmetic implementation" not in repr(e.events())
        await control(e, "retire")
        assert (
            not iv.trial(e.db, PID)
            and not e.db.execute("SELECT 1 FROM atlas_variant").fetchone()
        )
        with pytest.raises(ValueError):
            await vector_map.view(e, PID, "", t["id"])


@host
@run
async def test_fault_mid_switch_and_tamper(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await candidate(e)
        old = live(e)
        e.db.execute("""CREATE TRIGGER reject_switch BEFORE INSERT ON events
         WHEN NEW.event_type='INDEX_SWITCHED' BEGIN SELECT RAISE(ABORT,'test fault'); END;""")
        with pytest.raises(sqlite3.IntegrityError):
            await control(e, "activate")
        assert iv.alias(e.db, PID) == (1, "original") and live(e) == old
        assert iv.trial(e.db, PID)["state"] == "EVALUATED"
        e.db.execute("DROP TRIGGER reject_switch")
        e.db.execute(
            "UPDATE atlas_variant SET proposal=? WHERE path='app.py'", (vector(False),)
        )
        with pytest.raises(ValueError):
            await control(e, "activate")
        assert live(e) == old


@host
@run
async def test_revision_and_space(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await candidate(e)
        with patch.object(iv.ep, "SPACE", "a" * 64), pytest.raises(ValueError):
            await control(e, "activate")
        e.cfg.allowed_projects[PID].exclude = ["app.py"]
        with pytest.raises(ValueError):
            await control(e, "activate")
        e.cfg.allowed_projects[PID].exclude = []
        (e.cwd / "app.py").write_text("def add(x): return x\n")
        commit(e.cwd)
        with pytest.raises(ValueError):
            await control(e, "activate")
        await atlas.refresh(e, PID)
        assert not iv.trial(e.db, PID)
        assert not e.db.execute("SELECT * FROM atlas_variant").fetchall()


@host
@run
async def test_old_batch_cannot_write_after_rollback(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await init(e)
        original = live(e)
        paused = asyncio.Event()
        wake = asyncio.Event()

        async def late(*args, **kw):
            paused.set()
            await wake.wait()
            return await encode(args[1])

        with patch.object(memory, "leased_embed", side_effect=late):
            old = asyncio.create_task(atlas.fill(e, PID))
            await paused.wait()
        await control(e, "extend")
        await atlas.fill(e, PID)
        await control(e, "evaluate")
        await control(e, "activate")
        await control(e, "rollback")
        wake.set()
        with pytest.raises(ValueError):
            await old
        assert live(e) == original


@host
@run
async def test_rebuild_unchanged_scores_and_broken_vector(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await init(e)
        await atlas.fill(e, PID)
        original = live(e)
        await control(e, "rebuild")
        await atlas.fill(e, PID)
        with pytest.raises(ValueError):
            await control(e, "evaluate", cases=CASES[:1] * 2)
        await control(e, "evaluate")
        with pytest.raises(ValueError):
            await control(e, "activate")
        await control(e, "retire")
        await control(e, "rebuild")
        with (
            patch.object(memory, "embed", return_value=[bytes(1024)] * 2),
            pytest.raises(ValueError),
        ):
            await atlas.fill(e, PID)
        assert iv.trial(e.db, PID)["state"] == "FAILED" and live(e) == original
        with patch.object(
            iv.time, "time", return_value=iv.trial(e.db, PID)["started"] + iv.TTL + 1
        ):
            assert iv.expire(e, PID, iv.trial(e.db, PID))
        assert not iv.trial(e.db, PID)


@host
@run
async def test_auth(e):
    await init(e)
    app = FastAPI()
    auth = Access()
    iv.mount(app, e, auth, lambda: None)
    url = "/api/index/demo"
    body = {
        "action": "extend",
        "revision": memory.head(memory.scope(e, PID, False)[2]),
        "epoch": 0,
        "confirmed": True,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as c:
        assert (await c.post(url, json=body)).status_code == 401
        for role in ["read", "control"]:
            key = auth.new()
            auth.pair({"code": auth.sessions[key]["code"], "role": role})
            c.cookies.set("pc_session", key)
            assert (await c.post(url, json=body)).status_code == 403
            h = {"X-CSRF": auth.sessions[key]["csrf"]}
            with patch.object(local_order, "present", return_value=True):
                assert (await c.post(url, json=body, headers=h)).status_code == (
                    200 if role == "control" else 403
                )
        assert (
            await c.post("/api/index/other", json=body, headers=h)
        ).status_code == 409
        assert (
            await c.post(url, json=body | {"action": "train"}, headers=h)
        ).status_code == 422


@host
@run
async def test_same_score_different_cases_and_git_lineage(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await candidate(e)
        t = iv.trial(e.db, PID)
        await control(
            e, "evaluate", cases=[c | {"query": c["query"] + " again"} for c in CASES]
        )
        assert t["receipt"] != iv.trial(e.db, PID)["receipt"]
        with pytest.raises(ValueError):
            await control(e, "activate", receipt=t["receipt"])
        await control(e, "activate")
        current = live(e)
        (e.cwd / "README.md").write_text("new description\n")
        commit(e.cwd)
        await atlas.refresh(e, PID)
        assert iv.alias(e.db, PID) == (3, t["id"]) and not iv.trial(e.db, PID)
        assert live(e)[: len(current)] == current
        assert any(row["event_type"] == "INDEX_BASE_CHANGED" for row in e.events())


@host
@run
async def test_busy_and_wrong_generation(e):
    from worker.lab_workloads import Busy

    await init(e)
    with patch.object(local_order, "present", return_value=True):
        await control(e, "extend")
        with patch.object(memory, "leased_embed", side_effect=Busy) as request:
            with pytest.raises(ValueError, match="generation unavailable"):
                await vector_map.view(e, PID, "safe", "0" * 32)
            request.assert_not_called()
            assert await atlas.fill(e, PID) == 0
            assert iv.trial(e.db, PID)["state"] == "BUILDING"
        with patch.object(memory, "embed", side_effect=encode):
            assert await atlas.fill(e, PID)
            assert iv.trial(e.db, PID)["state"] == "READY"


@host
@run
async def test_resume_after_restart_and_late_reader(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        setup(e)
        (e.cwd / "units.py").write_text(
            "".join(f"def unit{i}(): return {i}\n" for i in range(19))
        )
        commit(e.cwd)
        await atlas.refresh(e, PID)
        await control(e, "extend")
        assert await atlas.fill(e, PID) == 8
        assert iv.trial(e.db, PID)["state"] == "BUILDING"
        again = Engine(e.cfg, e.cwd)
        again.daemon = True
        while iv.trial(again.db, PID)["state"] == "BUILDING":
            assert await atlas.fill(again, PID)
        await control(again, "evaluate")
        read = memory.bounded_read

        async def change(fn, *args):
            res = await read(fn, *args)
            if fn is vector_map.snapshot:
                await control(again, "activate")
                await control(again, "rollback")
            return res

        with (
            patch.object(memory, "bounded_read", side_effect=change),
            pytest.raises(ValueError, match="index changed"),
        ):
            await vector_map.view(again, PID, "")
        assert iv.alias(e.db, PID) == (3, "original")
        again.db.close()

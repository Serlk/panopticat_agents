"""Simultaneous Atlas projects, with deterministic writes against each snapshot."""

import asyncio
import shutil
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from worker import atlas, memory
from worker import index_versions as iv

from .test_index_fence import after_read, encoder, unrelated
from .test_index_proposals import ready, view
from .test_index_versions import CASES, PID, control, init, live
from .test_memory import vector
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

OTHER = "sibling"


async def projects(e):
    await init(e)
    other = e.cwd.parent / OTHER
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects[OTHER] = e.cfg.allowed_projects[PID].model_copy(
        update={"path": str(other)}
    )
    e.register(other, OTHER)
    await atlas.refresh(e, OTHER)
    e.db.execute(
        "UPDATE rag_units SET vector=? WHERE project=? AND path='app.py'",
        (vector(), OTHER),
    )


async def command(e, pid, action, **kw):
    t = iv.trial(e.db, pid) or {}
    op = {
        "action": action,
        "id": t.get("id"),
        "epoch": iv.alias(e.db, pid)[0],
        "revision": memory.head(memory.scope(e, pid, False)[2]),
        "receipt": t.get("receipt"),
        "confirmed": True,
    }
    if action == "evaluate":
        op["cases"] = CASES
    await iv.perform(e, pid, iv.Control.model_validate(op | kw), lambda: None)


@host
@run
async def test_two_projects_commit_through_independent_wal_noise(e):
    await projects(e)
    read = memory.bounded_read
    joined = asyncio.Event()
    entered = set()
    seen = []
    with (
        encoder() as model,
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):

        async def noise(fn, *args):
            result = await read(fn, *args)
            if fn in (iv.planned_baseline, iv.verified_trial, iv.assess):
                pid = args[1]
                seen.append((fn, pid))
                if fn is iv.planned_baseline:
                    entered.add(pid)
                    if len(entered) == 2:
                        joined.set()
                    await asyncio.wait_for(joined.wait(), 5)
                unrelated(e)
                other.execute("UPDATE heartbeat SET at=at+1")
            return result

        async def both(action):
            await asyncio.gather(*(command(e, p, action) for p in (PID, OTHER)))

        with patch.object(memory, "bounded_read", side_effect=noise):
            before = live(e)
            await both("extend")
            assert set(entered) == {PID, OTHER}
            assert await atlas.fill(e, PID) > 0
            active, filled = await asyncio.gather(
                command(e, PID, "evaluate"), atlas.fill(e, OTHER)
            )
            assert active is None and filled > 0
            await command(e, OTHER, "evaluate")
            await both("activate")
            for pid in (PID, OTHER):
                t = iv.trial(e.db, pid)
                assert t["state"] == "ACTIVE" and iv.alias(e.db, pid) == (2, t["id"])
            await both("rollback")
            assert live(e) == before and not e.index_controls
            for pid in (PID, OTHER):
                assert iv.alias(e.db, pid) == (3, "original")
                assert seen.count((iv.assess, pid)) == 1
            assert model.await_count <= 4


@host
@run
async def test_plan_and_switch_tolerate_other_project_indexing(e):
    await projects(e)
    await control(e, "propose", proposal=view(e)["token"])
    ident = view(e)["draft"]
    with (
        encoder(),
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):

        def change(n):
            other.execute(
                "UPDATE rag_units SET vector=? WHERE project=?",
                (vector(n % 2 == 0), OTHER),
            )

        with after_read(iv.planned_baseline, change):
            await control(e, "plan", proposal=ident, cases=CASES)
            await control(e, "extend", proposal=ident)
        with after_read(iv.verified_trial, change):
            assert await atlas.fill(e, PID)
            await control(e, "evaluate")
            await control(e, "activate")
            assert iv.alias(e.db, PID) == (2, ident)
            await control(e, "rollback")
            assert view(e)["items"][0]["stage"] == "ROLLED_BACK"


@host
@run
async def test_second_collision_checks_exact_project_bytes_and_layout(e):
    with (
        encoder(),
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):
        await ready(e)
        await control(e, "evaluate")
        before = live(e)
        alias = iv.alias(e.db, PID)
        baseline = iv.projection(e.db, PID)
        for sql in [
            "UPDATE rag_units SET rowid=rowid+200",
            "UPDATE rag_units SET vector=zeroblob(1024) WHERE vector IS NOT NULL",
            "UPDATE rag_units SET refs='[\"changed\"]'",
            "UPDATE rag_files SET oid='changed'",
            "INSERT INTO rag_files VALUES('demo','else.py','oid',1,'pending')",
            "UPDATE atlas_variant SET proposal=X'' WHERE proposal IS NOT NULL",
            "INSERT INTO atlas_variant VALUES('demo','missing',2,'x',NULL,NULL)",
            "UPDATE atlas_trial SET receipt='changed'",
            "UPDATE atlas_alias SET epoch=epoch+1",
            "CREATE TABLE unrelated_schema_change(id)",
        ]:

            def collide(n, mutation=sql):
                if n == 1:
                    unrelated(e)
                else:
                    other.execute(mutation)

            backup = sqlite3.connect(":memory:")
            try:
                other.backup(backup)
                with (
                    after_read(iv.verified_trial, collide) as seen,
                    pytest.raises((iv.Busy, ValueError)),
                ):
                    await control(e, "activate")
                assert (
                    len(seen) == 2 and not e.db.in_transaction and not e.index_controls
                )
                assert not e.db.execute(
                    "SELECT 1 FROM events WHERE event_type='INDEX_SWITCHED'"
                ).fetchone()
            finally:
                backup.backup(other)
                backup.close()
            assert (
                live(e) == before
                and iv.alias(e.db, PID) == alias
                and iv.projection(e.db, PID) == baseline
            )
        await control(e, "activate")


@host
@run
async def test_background_admission_is_shared_with_api_before_inference(e):
    await init(e)
    with encoder() as model:
        await control(e, "extend")
        with iv.admitted(e, PID):
            assert await atlas.fill(e, PID) == 0
            with pytest.raises(iv.Busy):
                await control(e, "retire")
        with patch.object(iv, "MAX_TRIALS", 1), iv.admitted(e, OTHER):
            assert await atlas.fill(e, PID) == 0
        assert model.await_count == 0 and not e.index_controls
        assert await atlas.fill(e, PID) > 0
        assert model.await_count == 1 and not e.index_controls


@host
@run
async def test_pause_between_guard_and_writer_leaves_resumable_batch(e):
    from .test_atlas import setup
    from .test_file_view import commit

    setup(e)
    (e.cwd / "units.py").write_text(
        "".join(f"def unit{i}(): return {i}\n" for i in range(19))
    )
    commit(e.cwd)
    await atlas.refresh(e, PID)
    with (
        encoder() as model,
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):
        await control(e, "extend")
        original = iv.immediate

        def pause():
            other.execute(
                "UPDATE options SET config=json_set(config,'$.paused',json('true'))"
            )

        def resume():
            other.execute(
                "UPDATE options SET config=json_set(config,'$.paused',json('false'))"
            )

        def pause_at_commit(engine):
            pause()
            return original(engine)

        def pending():
            return e.db.execute(
                "SELECT COUNT(*) FROM atlas_variant WHERE proposal IS NULL"
            ).fetchone()[0]

        before = pending()
        assert before > 8
        with patch.object(iv, "immediate", side_effect=pause_at_commit):
            assert await atlas.fill(e, PID) == 0
        assert model.await_count == 1 and pending() == before and not e.index_controls
        assert iv.trial(e.db, PID)["state"] == "BUILDING"
        assert await atlas.fill(e, PID) == 0 and model.await_count == 1
        resume()
        assert await atlas.fill(e, PID) == 8
        while pending() > 8:
            assert await atlas.fill(e, PID) > 0
        left = pending()
        with after_read(iv.verified_trial, lambda _: pause()):
            assert await atlas.fill(e, PID) == 0
        assert (
            pending() == left
            and left > 0
            and iv.trial(e.db, PID)["state"] == "BUILDING"
        )
        assert not e.db.execute(
            "SELECT 1 FROM events WHERE event_type='INDEX_VALIDATION_FAILED'"
        ).fetchone()
        resume()
        assert await atlas.fill(e, PID) > 0
        assert iv.trial(e.db, PID)["state"] == "READY" and not e.index_controls

"""One disposable signed release. No process launches or production data."""

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import patch

import pytest

from worker import (
    context,
    dispatch,
    memory,
    profiles,
    runtime,
    skill_release,
    skill_review,
    skill_shadow,
    store,
)
from worker import lab_registry as reg

from .skill_validation_pilot import running
from .test_file_view import commit
from .test_lease_contention import writer
from .test_skill_followup import client, setup
from .test_skill_release import reviewed
from .test_skill_review import authority
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@asynccontextmanager
async def issued(e):
    files = setup(e)
    pub, key = authority(e)
    with patch.object(skill_review, "PUBLIC", pub.parent):
        async with client(e) as c:
            _, raw = await reviewed(e, c, key)
            skill_release.activate(e, "demo", raw, reg.sha(raw))
            t = running(e)
            assert t["profile"]["skill_versions"]["codex"]
            yield t, files, pub, json.loads(raw)


@host
@run
async def test_two_reports_once_each_then_fresh_verification(e):
    async with issued(e) as (t, files, pub, packet):
        p = profiles.stored(e, "demo")[1]

        def allowed():
            return context.matches_selection(e, p, t["profile"], "codex")

        with patch.object(
            skill_shadow, "recorded", wraps=skill_shadow.recorded
        ) as read:
            assert allowed()
            assert [call.args[2] for call in read.call_args_list] == [
                packet["receipt"],
                packet["source"],
            ]
        for path in (
            files["physics"],
            files["geometry"],
            pub,
            reg.path_for(e.root, packet["scope"], packet["source_report"]),
            reg.path_for(e.root, packet["scope"], packet["report"]),
        ):
            raw = path.read_bytes()
            stamp = path.stat()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            assert not allowed()
            path.write_bytes(raw)
            assert allowed()
        with writer(e) as other:
            other.execute(
                "UPDATE lab_objects SET body=json_set(body,'$.status','HISTORICAL') WHERE kind='skill_review'"
            )
        assert not allowed()


@host
@run
async def test_git_config_runs_outside_writer_and_loop_and_admission_is_single_use(e):
    async with issued(e) as (t, _, _, _):
        main = threading.get_ident()
        load = dispatch._prepare_config
        started = threading.Event()
        proceed = threading.Event()

        def slow(git):
            assert threading.get_ident() != main
            started.set()
            assert proceed.wait(4)
            return load(git)

        async def submit():
            async with dispatch.publication(e, t) as row:
                assert e.db.in_transaction
                row["output_bytes"] = 22

        with writer(e) as peer, patch.object(dispatch, "_prepare_config", slow):
            task = asyncio.create_task(submit())
            try:
                assert await asyncio.to_thread(started.wait, 3)
                assert not e.db.in_transaction
                peer.execute("BEGIN IMMEDIATE")
                peer.rollback()
            finally:
                proceed.set()
            await task
        assert e.get(t["task_id"])["output_bytes"] == 22
        validate, prepare = dispatch.validation(e, t)
        await prepare()
        with store.immediate_writer(e):
            validate()
            with pytest.raises(ValueError, match="missing Git"):
                validate()


@host
@run
async def test_retry_after_busy_rechecks_head(e):
    async with issued(e) as (t, _, _, _):
        original = store.immediate_writer
        lost = []

        @contextmanager
        def contested(db):
            if not lost:
                with writer(db) as peer:
                    peer.execute("BEGIN IMMEDIATE")
                    with pytest.raises(store.WriterBusy), original(db):
                        pytest.fail("overlapping writers")
                    peer.rollback()
                (db.cwd / "moved").write_text("new base")
                commit(db.cwd)
                lost.append(1)
                raise store.WriterBusy
            with original(db):
                yield

        with (
            patch.object(store, "immediate_writer", contested),
            patch.object(
                dispatch, "_prepare_config", wraps=dispatch._prepare_config
            ) as load,
            patch.object(memory, "head", wraps=memory.head) as head,
            pytest.raises(ValueError, match="profile changed"),
        ):
            async with dispatch.publication(e, t):
                pytest.fail("published a stale revision")
        assert (
            lost
            and load.call_count == 2
            and head.call_count == 1
            and not e.db.in_transaction
        )
        assert e.get(t["task_id"])["updated"] == t["updated"]


@host
@run
async def test_unit_admission_rechecks_signer_after_git(e):
    async with issued(e) as (t, _, pub, _):
        t["attempts"][-1]["delivery"] = "MAY_HAVE_SENT"
        e.save(t)
        job = e, t["task_id"]
        admit, prepare = dispatch.unit_guard(e, t, pinned=True)

        async def replace_signer():
            await prepare()
            pub.write_bytes(b"X" * 32)

        token = runtime.provider_admission.set((job, admit, replace_signer))
        try:
            with pytest.raises(ValueError, match="profile changed"):
                await runtime.register_unit(job, "fixture", None)
        finally:
            runtime.provider_admission.reset(token)
        assert not e.db.execute("SELECT 1 FROM units").fetchone()
        assert not e.db.in_transaction


@host
@run
async def test_cancellation_between_observation_and_writer(e):
    async with issued(e) as (t, _, _, _):
        validate, prepare = dispatch.validation(e, t)
        await prepare()
        with writer(e) as peer:
            peer.execute("INSERT INTO signals VALUES(?,?)", (t["task_id"], "cancel"))
        with pytest.raises(asyncio.CancelledError), store.immediate_writer(e):
            validate()
        assert not e.db.in_transaction


@host
@run
async def test_commit_after_prepare_before_first_begin_is_rejected(e):
    async with issued(e) as (t, _, _, _):
        validate, prepare = dispatch.validation(e, t)
        await prepare()
        (e.cwd / "first").write_text("new base without contention")
        commit(e.cwd)
        with (
            pytest.raises(ValueError, match="profile changed"),
            store.immediate_writer(e),
        ):
            validate()


@host
@run
async def test_config_changed_after_first_prepare_is_rejected(e):
    async with issued(e) as (t, _, _, _):
        validate, prepare = dispatch.validation(e, t)
        await prepare()
        cfg = e.cwd / ".git" / "config"
        with cfg.open("ab") as f:
            f.write(b"\n# fixture only\n")
        with (
            pytest.raises(ValueError, match="profile changed"),
            store.immediate_writer(e),
        ):
            validate()

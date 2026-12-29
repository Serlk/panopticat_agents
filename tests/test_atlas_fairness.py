"""Atlas foreground admission and independent retries on disposable projects."""

import asyncio
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from worker import atlas, briefing, lab_workloads, local_order, memory
from worker import index_versions as iv

from .test_atlas import setup
from .test_index_contention import OTHER, projects
from .test_index_versions import PID, control, init, live
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@host
@run
async def test_cached_text_and_refused_search_do_not_starve_other_projects(e):
    setup(e)
    await atlas.refresh(e, PID)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
    ):
        started = time.monotonic()
        first = await briefing.lookup(e, PID, "add", "context", True, 5)
        assert first["mode"] == "NPU" and e.rag_idle_after >= started + 25
        assert not atlas.idle(e)
        e.rag_idle_after = 0
        result = await briefing.lookup(e, PID, "add", "context", True, 5)
        assert (
            result["mode"] == "CACHE"
            and result["untrusted_matches"] == first["untrusted_matches"]
        )
        req = memory.Search(query="add", semantic=False)
        out = await memory.search(e, PID, req, client=True)
        assert out["mode"] == "TEXT" and out["untrusted_matches"]
        e.memory_busy.add(PID)
        assert not atlas.idle(e)
        with pytest.raises(ValueError, match="memory busy"):
            await memory.search(e, PID, req, client=True)
        e.memory_busy.clear()
        assert device.await_count == 1 and e.rag_idle_after == 0 and atlas.idle(e)
        assert await atlas.fill(e, PID, background=True) > 0
        assert device.await_count == 2 and atlas.idle(e)


@host
@run
async def test_bad_snapshot_does_not_back_off_healthy_sibling(e):
    await projects(e)
    last, retry = {}, {}
    old = live(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
    ):
        start = time.monotonic()
        with patch.object(
            atlas, "labels_for", side_effect=ValueError("stale snapshot")
        ):
            assert await atlas.encode_turn(e, last, retry) == 8
        assert set(last) == {PID} and retry[PID] >= start + 60
        assert atlas.idle(e) and not device.called
        await atlas.encode_turn(e, last, retry)
        assert live(e) == old and device.await_count == 1 and set(last) == {PID, OTHER}
        assert not e.db.execute(
            "SELECT 1 FROM rag_units WHERE project=? AND vector IS NULL", (OTHER,)
        ).fetchone()
        await atlas.encode_turn(e, last, retry)
        assert device.await_count == 1 and set(last) == {PID}
        retry[PID] = time.monotonic() - 1
        await atlas.encode_turn(e, last, retry)
        assert live(e) != old and device.await_count == 2 and not retry
        await atlas.encode_turn(e, last, retry)
        assert not last


@host
@run
async def test_shared_device_failure_and_busy_are_distinct(e):
    await projects(e)
    last, retry = {}, {}
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(
            memory, "embed", side_effect=OSError("test device offline")
        ) as device,
    ):
        start = time.monotonic()
        await atlas.encode_turn(e, last, retry)
        assert e.rag_encoder_retry >= start + 60 and not atlas.idle(e)
        await atlas.encode_turn(e, last, retry)
        assert set(last) == {PID} and device.await_count == 1
        e.rag_encoder_retry = 0
        device.side_effect = lab_workloads.Busy()
        await atlas.encode_turn(e, last, retry)
        assert device.await_count == 2 and set(retry) == {PID} and atlas.idle(e)
        assert not lab_workloads.occupied(e, "NPU")


@host
@run
async def test_interactive_arrival_during_background_read_defers_both_indexes(e):
    await init(e)
    initial = live(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
    ):
        original = memory.pre_dispatch

        async def late(*args):
            await original(*args)
            atlas.interactive(e)

        for trial in (False, True):
            e.rag_idle_after = 0
            if trial:
                await control(e, "extend")
            retry = {}
            with patch.object(memory, "pre_dispatch", new=late):
                await atlas.encode_turn(e, {}, retry)
            assert not retry and live(e) == initial and not device.called
        assert iv.trial(e.db, PID)["state"] == "BUILDING"
        e.rag_idle_after = 0
        await atlas.encode_turn(e, {}, retry)
        assert device.await_count == 1 and iv.trial(e.db, PID)["state"] == "READY"


@host
@run
async def test_queue_and_host_reservations_defer_before_disk_read(e):
    setup(e)
    await atlas.refresh(e, PID)
    with patch.object(local_order, "present", return_value=True):
        response = asyncio.get_running_loop().create_future()
        req = SimpleNamespace(priority=0, response=response)
        e.semantic_queue = [req]
        assert not atlas.idle(e)
        req.priority = 1
        assert not atlas.idle(e)
        response.cancel()
        assert atlas.idle(e)
        e.semantic_queue = []
        token = lab_workloads.claim(e, "device-NPU", "NPU", "EMBEDDINGS", "fixture")
        try:
            assert not atlas.idle(e)
        finally:
            lab_workloads.release(e, token)
        assert atlas.idle(e)
        e.cfg.local_order = False
        assert not atlas.idle(e)


@host
@run
async def test_supervisor_survives_transient_sqlite_but_propagates_cancel_and_corruption(
    e,
):
    def error(code):
        exc = sqlite3.OperationalError("synthetic sqlite fault")
        exc.sqlite_errorcode = code
        return exc

    sleep = AsyncMock()
    with (
        patch.object(atlas, "asyncio", SimpleNamespace(sleep=sleep)),
        patch.object(local_order, "battery", return_value=False),
        patch.object(
            atlas,
            "idle",
            side_effect=[
                error(sqlite3.SQLITE_BUSY_SNAPSHOT),
                error(sqlite3.SQLITE_LOCKED),
                False,
                asyncio.CancelledError(),
            ],
        ),
    ):
        with pytest.raises(asyncio.CancelledError):
            await atlas.encode_pending(e)
        assert [x.args[0] for x in sleep.await_args_list] == [8] * 4
        with (
            patch.object(atlas, "idle", side_effect=error(sqlite3.SQLITE_CORRUPT)),
            pytest.raises(sqlite3.OperationalError),
        ):
            await atlas.encode_pending(e)


@host
@run
async def test_cancel_during_encoding_releases_the_device_without_committing(e):
    await init(e)
    start = asyncio.Event()

    async def hold(_):
        start.set()
        await asyncio.Event().wait()

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=hold),
    ):
        before = live(e)
        task = asyncio.create_task(atlas.encode_turn(e, {}, {}))
        await asyncio.wait_for(start.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (
            live(e) == before
            and not e.semantic_queue
            and not lab_workloads.occupied(e, "NPU")
        )


@host
@run
async def test_second_wal_writer_does_not_block_lease_or_fail_challenger(e):
    await init(e)
    before = live(e)
    timeout = e.db.execute("PRAGMA busy_timeout").fetchone()[0]
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):
        for trial in (False, True):
            if trial:
                await control(e, "extend")
            other.execute("BEGIN IMMEDIATE")
            try:
                retry = {}
                start = time.monotonic()
                await atlas.encode_turn(e, {}, retry)
                assert time.monotonic() - start < 1
                assert not retry and live(e) == before and not device.called
                assert not e.db.in_transaction and not lab_workloads.occupied(e, "NPU")
                assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
            finally:
                other.rollback()
        assert iv.trial(e.db, PID)["state"] == "BUILDING"
        await atlas.encode_turn(e, {}, retry)
        assert device.await_count == 1 and iv.trial(e.db, PID)["state"] == "READY"


@host
@run
async def test_wal_writer_after_dispatch_keeps_live_index_intact(e):
    await init(e)
    before = live(e)
    validate = atlas.validate
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
        closing(
            sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
        ) as other,
    ):

        async def late(*args):
            await validate(*args)
            other.execute("BEGIN IMMEDIATE")

        with patch.object(atlas, "validate", new=late):
            try:
                retry = {}
                start = time.monotonic()
                await atlas.encode_turn(e, {}, retry)
                assert time.monotonic() - start < 1
                assert other.in_transaction and device.await_count == 1
                assert not retry and live(e) == before and not e.db.in_transaction
            finally:
                other.rollback()
        await atlas.encode_turn(e, {}, retry)
        assert live(e) != before and device.await_count == 2


@host
@run
async def test_changed_generation_during_queue_guard_prevents_dispatch(e):
    await init(e)
    original = memory.pre_dispatch

    async def switched(*args):
        await original(*args)
        iv.bump(e.db, PID, iv.alias(e.db, PID)[1])

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as device,
        patch.object(memory, "pre_dispatch", new=switched),
    ):
        with pytest.raises(ValueError, match="index switched"):
            await atlas.fill(e, PID, background=True)
        assert not device.called and atlas.idle(e)


@host
@run
async def test_bad_reply_but_not_bad_input_triggers_device_cooldown(e):
    await init(e)

    async def invalid_reply(rows):
        lab_workloads.sent(True)
        lab_workloads.sent(False)
        raise ValueError("invalid encoder response")

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(
            memory, "embed", side_effect=ValueError("input rejected")
        ) as device,
    ):
        await atlas.encode_turn(e, {}, {})
        assert atlas.idle(e)
        device.side_effect = invalid_reply
        await atlas.encode_turn(e, {}, {})
        assert not atlas.idle(e) and e.rag_encoder_retry > time.monotonic()
        assert not lab_workloads.occupied(e, "NPU")

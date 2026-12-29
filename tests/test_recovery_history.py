"""Restart and retention under isolated temporary WAL, never live workloads."""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import experience, lab_replay, server, task_outputs, trees
from worker.engine import Engine
from worker.policy import ROOT, load

from .test_monitor_history import entry
from .test_output_history import history, switched_owner
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run
from .test_task_outputs import check


def terminal(e, num, state="REJECTED", **fields):
    t = entry(e, num, status=state, **fields)
    i = t["task_id"]
    e.db.execute("INSERT INTO jobs VALUES(?,?,?)", (i, "demo", json.dumps(t)))
    e.folder(i).mkdir(mode=0o700)
    path = e.folder(i) / (".output-" + "0" * 32)
    path.write_text("orphan")
    os.utime(path, (1, 1))
    return i, path


@run
async def test_restart_reconciles_current_jobs_without_opening_history(e):
    e.daemon = True
    with patch.object(e, "start"):
        first = e.submit(job())["task_id"]
        second = e.submit(job())["task_id"]
    t = e.get(second)
    t.update(status="APPLYING", approval="f" * 64, tested="f" * 64)
    e.save(t)
    foreign, orphan = terminal(e, 3)
    assert [t["task_id"] for t in e.recovery_jobs()] == [second, first]
    with (
        patch.object(e, "all", side_effect=AssertionError),
        patch.object(task_outputs, "collect", side_effect=AssertionError),
        patch.object(e, "start") as start,
        e.lock(second),
    ):
        await e.recover()
        start.assert_called_once_with(first)
        assert e.get(second)["status"] == "APPLYING" and orphan.exists()
    e.cfg.allowed_projects.clear()
    await e.recover()
    assert e.get(first)["reason"] == "access_revoked"
    failed = e.get(second)
    assert failed["status"] == "FAILED"
    assert failed["reason"] == "verify_checkout_manually"
    assert not failed["approval"] and not failed["tested"]
    await task_outputs.sweep(e)
    assert orphan.exists() and not (e.root / ("lock-" + foreign)).exists()


@run
async def test_read_existing_before_upgrade_and_reject_corruption(e):
    e.db.execute("DROP INDEX jobs_recovery_extra")
    with patch.object(e, "start"):
        key = e.submit(job())["task_id"]
    row = e.get(key)
    row["status"] = "APPLYING"
    e.save(row)
    old = Engine(e.cfg, e.cwd, existing=True)
    try:
        assert [x["task_id"] for x in old.recovery_jobs()] == [key]
    finally:
        old.db.close()
    e.db.execute("INSERT INTO jobs VALUES('broken','demo','bad json')")
    again = Engine(e.cfg, e.cwd)
    try:
        with patch.object(again, "start") as start, pytest.raises(json.JSONDecodeError):
            await again.recover()
        start.assert_not_called()
        assert again.get(key)["status"] == "APPLYING"
        assert again.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        again.db.close()


@run
async def test_pages_survive_replacement_revalidate_under_lock_and_cancel(e):
    files = [
        terminal(e, n + 1, state)
        for n, state in enumerate(
            ["CANCELLED", "PROPOSAL_ACCEPTED", "COMPLETED", "REJECTED", "APPLIED"] * 4
        )
    ]
    peer = Engine(e.cfg, e.cwd, existing=True)
    try:
        i, path = files[10]
        active, protected = files[11]

        def update(key, status):
            row = peer.get(key)
            row["status"] = status
            peer.db.execute(
                "INSERT OR REPLACE INTO jobs VALUES(?,?,?)",
                (key, "demo", json.dumps(row)),
            )

        with e.lock(files[-1][0]):
            task = asyncio.create_task(task_outputs.sweep(e))
            await asyncio.sleep(0)
            assert not files[0][1].exists() and path.exists() and not task.done()
            # No read snapshot across a yield. Replace two unseen rowids.
            assert peer.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            update(i, "COMPLETED")
            update(active, "RUNNING")
            await task
        assert not path.exists() and protected.exists() and files[-1][1].exists()
        assert all(not p.exists() for k, p in files[:-1] if k != active)
        task = asyncio.create_task(task_outputs.sweep(e))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert files[-1][1].exists()
        await task_outputs.sweep(e)
        assert not files[-1][1].exists() and protected.exists()
    finally:
        peer.db.close()


@run
async def test_no_deletion_before_receipt_validation_or_after_revival(e):
    i, orphan = terminal(e, 1, outputs_v1={"items": {"malformed": {}}})
    _, partial = terminal(e, 2, "FAILED")
    j, live = terminal(e, 3)
    _, stale = terminal(e, 4)
    legacy = stale.with_name("check.log")
    legacy.write_text("before receipts")
    os.utime(legacy, (1, 1))
    original = task_outputs.collect

    def before_flock(engine, key):
        if key == j:
            t = e.get(j)
            t["status"] = "REVIEW_PENDING"
            e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), j))
        return original(engine, key)

    with patch.object(task_outputs, "collect", before_flock):
        await task_outputs.sweep(e)
    assert orphan.exists() and partial.exists() and live.exists()
    assert not stale.exists() and not legacy.exists()
    assert e.get(i)["outputs_v1"]["items"]


@run
async def test_monitor_sweeps_after_start_and_stops_cleanly(e):
    e.daemon = True
    _, orphan = terminal(e, 4)
    await e.recover()
    assert orphan.exists()
    with patch.object(e, "_monitor_workers", side_effect=asyncio.Event().wait):
        task = asyncio.create_task(e.monitor())
        try:
            async with asyncio.timeout(3):
                while orphan.exists():
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not any(t.get_coro().__qualname__ == "maintain" for t in asyncio.all_tasks())


async def _interrupt_writer(root):
    cfg = load(ROOT / "config.example.toml")
    cfg.workspace_root = str(root / "state")
    cfg.allowed_projects["demo"].path = str(root / "repo")
    engine = Engine(cfg, root / "repo", existing=True)
    key = (await switched_owner(engine))["task_id"]
    await check(engine, key, "test one", 1)
    await check(engine, key, "test two")
    records = await history(engine)
    (root / "receipt.json").write_text(json.dumps(records))
    with engine.lock(key), engine.transaction():
        engine.db.execute("DELETE FROM events")
        engine.db.execute("DELETE FROM jobs")
        os._exit(47)


@run
async def test_replay_exact_output_after_abrupt_writer_exit(e):
    e.register(e.cwd, "demo")
    head = trees.head(e.cwd)
    root = e.cwd.parent
    e.db.close()
    child = (
        "import asyncio,sys; from pathlib import Path; "
        "from tests.test_recovery_history import _interrupt_writer; "
        "asyncio.run(_interrupt_writer(Path(sys.argv[1])))"
    )
    proc = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-B", "-c", child, str(root)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=15,
        check=False,
    )
    assert proc.returncode == 47
    original = json.loads((root / "receipt.json").read_text())
    again = Engine(e.cfg, e.cwd)
    try:
        again.daemon = True
        await again.recover()
        await task_outputs.sweep(again)
        result = await experience.async_snapshot(again, "demo", replay={})
        replay = [x for x in result["timeline"] if "output" in x]
        assert len(original) == len(replay) == 4
        second, first = replay[-2:]
        assert (first["provider"], first["attempt"]) == ("kimi", 1)
        assert (second["provider"], second["attempt"]) == ("codex", 2)
        assert first["digest"] != second["digest"] == replay[0]["digest"]
        with pytest.raises(ValueError, match="invalid or expired"):
            lab_replay.resume(original[0]["event_cursor"], None)
        for before, after, expected in zip(
            original, replay, ["test two", "test one", "second", "first"], strict=True
        ):
            assert before["id"] == after["id"] and before["output"] == after["output"]
            link = before["output"]
            result = lab_replay.read_output(
                again, "demo", link["event"], link["ref"], 0
            )
            assert result["output"] == expected
        task = again.get(replay[0]["task_id"])
        assert task["status"] == "REVIEW_PENDING" and not task.get("approval")
        with pytest.raises(ValueError, match="no valid approval"):
            again.apply(task["task_id"], task["result_revision"])
        assert not again.live and trees.head(e.cwd) == head
        assert again.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        await again.close()
        again.db.close()


@run
async def test_busy_retention_does_not_stop_supervision(e):
    e.daemon = True
    resumed = asyncio.Event()

    async def workers():
        await asyncio.sleep(0)
        resumed.set()
        await asyncio.Event().wait()

    with (
        patch.object(e, "_monitor_workers", workers),
        patch.object(
            task_outputs, "sweep", side_effect=sqlite3.OperationalError("busy")
        ) as sweep,
    ):
        task = asyncio.create_task(e.monitor())
        try:
            await asyncio.wait_for(resumed.wait(), 1)
            assert not task.done() and e.output_sweep_status == "DEFERRED"
            sweep.assert_awaited_once()
            with patch.object(server, "managed", return_value=""):
                health = (await server.build(e).call_tool("kimi_health", {}))[1]
            assert health["output_sweep"] == "DEFERRED"
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

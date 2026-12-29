"""Loop latency during ordinary CPU completion. Disposable SQLite and sandbox only."""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import ipc, runtime
from worker import lab_workloads as hw
from worker.policy import require
from worker.server import build
from worker.store import contended

from .test_lease_contention import writer
from .test_rag_reports import client, pair
from .test_system import fix, fixture, submit

CASES = ("slot", "cancel", "unit", "result", "retirement", "rpc", "web")


async def probe(e, other, case):
    """Collide once, after a real sandbox check where applicable."""
    require(case in CASES, "unknown case")
    e.daemon = True
    mark = []
    tick = asyncio.get_running_loop().create_future()
    released = asyncio.Event()
    launches = 0

    def unlock():
        other.rollback()
        released.set()

    def write():
        require(not mark, "repeated action")
        other.execute("BEGIN IMMEDIATE")
        mark.append(time.monotonic())
        loop = asyncio.get_running_loop()
        loop.call_later(0.015, lambda: tick.set_result(time.monotonic()))
        loop.call_later(0.120, unlock)

    task = None
    if case not in ("slot", "cancel"):
        with patch.object(runtime, "invoke", fix):
            task = (await submit(e, paths=["app.py"]))["task_id"]
        require(e.task(task)["status"] == "REVIEW_PENDING", "fixture task")

    inactive, offline, release = hw.inactive, runtime.offline, hw.release

    async def stopped(unit):
        nonlocal launches
        launches += 1
        idle = await inactive(unit)
        require(idle, "unit not stopped")
        if case == "unit":
            write()
        return idle

    async def tested(*args, **kwargs):
        result = await offline(*args, **kwargs)
        if case == "result":
            write()
        return result

    def end(service, token):
        if case in ("retirement", "rpc", "web"):
            write()
        return release(service, token)

    async def run():
        if case == "rpc":
            # Use a short private path to stay below AF_UNIX's path limit.
            with (
                tempfile.TemporaryDirectory(dir="/tmp") as tmp,
                patch.object(ipc, "address", return_value=Path(tmp) / "s"),
                patch.object(Path, "cwd", return_value=e.cwd),
            ):
                async with await ipc.listen(e, ipc.address(), reload=False):
                    response = await build(None).call_tool(
                        "kimi_test", {"task_id": task}
                    )
                    result = response[1]
                    require(
                        result["exit"] == 0
                        and result["revision"] == e.task(task)["result_revision"],
                        "wrong reply",
                    )
            return "checked"
        if case == "web":
            async with client(e) as c:
                csrf = await pair(e, c, "control")
                t = e.task(task)
                res = await c.post(
                    "/api/providers",
                    headers={"x-csrf": csrf},
                    json={
                        "action": "test",
                        "task_id": task,
                        "expected_updated": t["updated"],
                        "expected_revision": t["result_revision"],
                    },
                )
                require(
                    res.status_code == 200 and res.json()["message"] == "exit 0",
                    "wrong response",
                )
            return "checked"
        if task:
            result = await e.test(task)
            require(result["exit"] == 0, "fixture check failed")
            return "checked"
        with e.slot("BALANCED", {"task_id": "fixture", "project": "demo"}):
            write()
            if case == "cancel":
                raise asyncio.CancelledError
            return "returned"

    with (
        patch.object(hw, "inactive", new=stopped),
        patch.object(runtime, "offline", new=tested),
        patch.object(hw, "release", new=end),
    ):
        try:
            outcome = await run()
        except asyncio.CancelledError:
            outcome = "cancelled"
        except sqlite3.OperationalError as exc:
            if not contended(exc):
                raise
            outcome = "sqlite_busy"
    end_time = time.monotonic()
    require(len(mark) == 1, "missing collision")
    pending = hw.projection(e, "demo")[1]
    first = await tick
    await released.wait()
    await hw.reconcile(e)
    completed = e.db.execute(
        "SELECT COUNT(*) FROM events WHERE event_type='TEST_COMPLETED'"
    ).fetchone()[0]
    state = e.task(task) if task else {}
    require(not e.db.in_transaction and not state.get("approval"), "unexpected state")
    return {
        "outcome": outcome,
        "unit_stops": launches,
        "return_ms": round((end_time - mark[0]) * 1000, 2),
        "timer_ms": round((first - mark[0]) * 1000, 2),
        "at_return": pending[0]["state"] if pending else "FREE",
        "after_reconcile": "HELD" if hw.occupied(e) else "FREE",
        "remaining_units": e.db.execute("SELECT COUNT(*) FROM units").fetchone()[0],
        "test_events": completed,
        "tested": bool(task and state["tested"] == state["result_revision"]),
    }


async def probe_epoch(e, other):
    from worker import lab_jobs

    from .test_lab_jobs import queued

    i, _ = queued(e, epochs=1)
    original = lab_jobs.epoch
    loop = asyncio.get_running_loop()
    tick = loop.create_future()
    marks = []
    released = asyncio.Event()

    def unlock():
        other.rollback()
        released.set()

    async def completed(*args):
        result = await original(*args)
        other.execute("BEGIN IMMEDIATE")
        marks.append(time.monotonic())
        loop.call_later(0.015, lambda: tick.set_result(time.monotonic()))
        loop.call_later(0.12, unlock)
        return result

    outcome = "returned"
    with patch.object(lab_jobs, "epoch", new=completed):
        try:
            await e.schedule(i)
        except sqlite3.OperationalError as exc:
            if not contended(exc):
                raise
            outcome = exc.sqlite_errorname
    require(len(marks) == 1, "expected exactly one epoch")
    first = await tick
    await released.wait()
    state = lab_jobs.get(e, i)
    return {
        "outcome": outcome,
        "calls": len(marks),
        "timer_ms": round((first - marks[0]) * 1000, 2),
        "status": state["status"],
        "epoch": state["epoch"],
        "lease": e.db.execute("SELECT COUNT(*) FROM lab_leases").fetchone()[0],
    }


async def main():
    require(os.getenv("TEST_ISOLATION") == "1", "only temporary fixtures")
    report = {"writer_ms": 120, "timer_ms": 15}
    for case in (*CASES, "training_epoch"):
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(Path(tmp))
            try:
                with writer(e) as other:
                    report[case] = (
                        await probe_epoch(e, other)
                        if case == "training_epoch"
                        else await probe(e, other, case)
                    )
            finally:
                await e.close()
                e.db.close()
    print(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(main())

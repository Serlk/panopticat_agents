"""Measure writer contention before local work. Isolated synthetic fixtures only."""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import ipc, lab_jobs, lab_workloads, runtime
from worker.policy import require
from worker.server import build
from worker.store import WriterBusy

from .test_lab_jobs import queued
from .test_lease_contention import writer
from .test_rag_reports import client, pair
from .test_system import fix, fixture, submit

CASES = ("start", "revoke", "web", "rpc", "claimed", "unit", "epoch")


async def probe(e, db, case):
    require(case in CASES, "invalid scenario")
    marks = []
    loop = asyncio.get_running_loop()
    tick = loop.create_future()
    released = asyncio.Event()
    spawned = 0

    def unlock():
        db.rollback()
        released.set()

    def hold():
        require(not marks, "unexpected retry")
        db.execute("BEGIN IMMEDIATE")
        marks.append(time.monotonic())
        loop.call_later(0.015, lambda: tick.set_result(time.monotonic()))
        loop.call_later(0.120, unlock)

    if case in ("start", "revoke", "epoch"):
        i, req = queued(e, epochs=1)
    else:
        with patch.object(runtime, "invoke", new=fix):
            item = await submit(e, paths=["app.py"])
        i = item["task_id"]
        require(item["status"] == "REVIEW_PENDING", "expected review")
    launch = asyncio.create_subprocess_exec
    run = runtime.run
    claim = lab_workloads.claim

    async def observe(*args, **kw):
        nonlocal spawned
        if args[0] == "/usr/bin/systemd-run":
            require(
                db.execute("SELECT COUNT(*) FROM units WHERE task=?", (i,)).fetchone()[
                    0
                ]
                == 1,
                "missing reservation",
            )
            spawned += 1
        return await launch(*args, **kw)

    async def collide(*args, **kw):
        if case in ("unit", "epoch"):
            hold()
        return await run(*args, **kw)

    def reserve(*args, **kw):
        token = claim(*args, **kw)
        if case == "claimed":
            hold()
        return token

    async def exercise():
        if case in ("start", "revoke", "web"):
            async with client(e) as c:
                c.headers["x-csrf"] = await pair(e, c, "control")
                url = "/api/lab/demo"
                if case == "start":
                    body = req.model_dump() | {"request_id": "2" * 32}
                elif case == "revoke":
                    body = {
                        "action": "revoke",
                        "dataset": req.dataset,
                        "version": req.version,
                        "digest": req.digest,
                    }
                else:
                    url = "/api/providers"
                    body = {
                        "action": "test",
                        "task_id": i,
                        "expected_revision": item["result_revision"],
                        "expected_updated": item["updated"],
                    }
                hold()
                reply = await c.post(url, json=body)
                return str(reply.status_code)
        if case == "rpc":
            with (
                tempfile.TemporaryDirectory(dir="/tmp") as tmp,
                patch.object(ipc, "address", return_value=Path(tmp) / "s"),
                patch.object(Path, "cwd", return_value=e.cwd),
            ):
                async with await ipc.listen(e, ipc.address(), reload=False):
                    sdk = build(None)
                    hold()
                    result = await sdk.call_tool("kimi_test", {"task_id": i})
                    return "checked" if result[1]["exit"] == 0 else "failed"
        if case == "epoch":
            await e.schedule(i)
            return lab_jobs.get(e, i)["status"]
        return "checked" if (await e.test(i))["exit"] == 0 else "failed"

    with (
        patch.object(asyncio, "create_subprocess_exec", new=observe),
        patch.object(runtime, "run", new=collide),
        patch.object(lab_workloads, "claim", new=reserve),
    ):
        try:
            outcome = await exercise()
        except (sqlite3.OperationalError, WriterBusy, ValueError, RuntimeError) as exc:
            outcome = type(exc).__name__
        except Exception as exc:
            if type(exc).__name__ != "ToolError":
                raise
            outcome = "ToolError"
    end = time.monotonic()
    require(len(marks) == 1, "missing collision")
    first = await tick
    await released.wait()
    await lab_workloads.reconcile(e)
    await lab_jobs.check_orphan(e)
    return {
        "outcome": outcome,
        "timer_ms": round((first - marks[0]) * 1000, 2),
        "response_ms": round((end - marks[0]) * 1000, 2),
        "spawns": spawned,
        "reservations": sum(
            e.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("units", "lab_leases", "lab_workloads")
        ),
        "test_started": e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='TEST_STARTED'"
        ).fetchone()[0],
        "test_completed": e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='TEST_COMPLETED'"
        ).fetchone()[0],
    }


async def main():
    require(os.getenv("TEST_ISOLATION") == "1", "only temporary fixtures")
    report = {"timer_ms": 15, "scheduled_release_ms": 120}
    for case in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(Path(tmp))
            try:
                with writer(e) as other:
                    report[case] = await asyncio.wait_for(probe(e, other, case), 18)
            finally:
                await e.close()
                e.db.close()
    print(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(main())

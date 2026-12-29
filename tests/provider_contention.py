"""One disposable WAL database per measurement. Only deterministic test adapters."""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import lab_workloads

from .test_lease_contention import writer
from .test_providers import Fake, configure
from .test_system import fixture, job


def queued(e, pid):
    a = Fake(pid)
    configure(e, a)
    with patch.object(e, "start"):
        i = e.submit(job(kind="research", provider=pid))["task_id"]
    if pid == "kimi":
        e.db.execute("UPDATE breaker SET state='HALF_OPEN',probe=''")
    else:
        e.providers.save("pool/" + a.pool, state="HALF_OPEN", probe="")
    return i, a


def counts(e, i, a):
    return {
        "status": e.get(i)["status"],
        "calls": len(a.calls),
        "attempts": len(e.get(i).get("attempts", [])),
        "probe": bool(e.providers.pool(a)["probe"]),
        "assignments": e.db.execute(
            "SELECT count(*) FROM events WHERE task_id=? AND event_type='PROVIDER_ASSIGNED'",
            (i,),
        ).fetchone()[0],
        "turns": e.db.execute("SELECT count(*) FROM admissions").fetchone()[0],
    }


async def probe(e, pid, case):
    i, a = queued(e, pid)
    tick = asyncio.get_running_loop().create_future()
    claim = lab_workloads.claim
    started = []
    with writer(e) as db:

        def collide(*args, **kw):
            token = claim(*args, **kw)
            if not started:
                db.execute("BEGIN IMMEDIATE")
                started.append(time.monotonic())
                loop = asyncio.get_running_loop()
                loop.call_later(0.015, lambda: tick.set_result(time.monotonic()))
                loop.call_later(0.120, db.rollback)
            return token

        if case == "abort":
            e.db.execute("""CREATE TEMP TRIGGER fail_running BEFORE INSERT ON jobs
              WHEN json_extract(NEW.body,'$.status')='RUNNING'
              BEGIN SELECT RAISE(ABORT,'forced rollback'); END""")
        try:
            with patch.object(
                lab_workloads, "claim", collide if case == "collision" else claim
            ):
                await e.schedule(i)
        except sqlite3.Error as exc:
            error = type(exc).__name__
        else:
            error = None
        report = {"error": error, **counts(e, i, a)}
        if case == "collision":
            report["tick_ms"] = round(1000 * ((await tick) - started[0]), 2)
            while db.in_transaction:
                await asyncio.sleep(0.01)
        return report


async def main():
    report = {}
    for pid in ("codex", "kimi"):
        for case in ("abort", "collision"):
            with tempfile.TemporaryDirectory() as root:
                e = fixture(Path(root))
                try:
                    report[pid + "_" + case] = await asyncio.wait_for(
                        probe(e, pid, case), 10
                    )
                finally:
                    await e.close()
                    e.db.close()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    if os.getenv("TEST_ISOLATION") != "1":
        raise SystemExit(77)
    asyncio.run(main())

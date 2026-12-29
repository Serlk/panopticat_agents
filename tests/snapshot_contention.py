"""Measure WAL contention on real scheduler paths, using synthetic repositories only."""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import runtime, trees
from worker.engine import Engine

from .test_lease_contention import writer
from .test_providers import Fake, configure
from .test_system import fixture, job


class PowerLoss(BaseException):
    """Skip ordinary error recovery while leaving the durable record for inspection."""


CASES = ("base", "edit", "reply", "unit", "revoke", "cancel", "restart")


async def probe(e, case):
    assert case in CASES
    loop = asyncio.get_running_loop()
    tick = loop.create_future()
    start = []
    commands = 0
    tasks = []
    with writer(e) as peer:

        def collide():
            assert not start
            peer.execute("BEGIN IMMEDIATE")
            start.append(time.monotonic())
            loop.call_later(0.015, lambda: tick.set_result(time.monotonic()))
            loop.call_later(0.120, peer.rollback)

        async def offline(cfg, files, **kw):
            nonlocal commands
            commands += 1
            if case == "edit":
                collide()
            if case == "revoke":
                e.cfg.allowed_projects["demo"].providers = []
            if case == "cancel":
                e.signal(i, "cancel")
            return (
                files | {"app.py": trees.encode(b"def add(a,b): return a+b\n")},
                {},
                {"code": 0, "output": "check"},
            )

        async def reply(*args):
            if case == "unit":
                collide()
                await runtime.register_unit((e, i), "fake.service", None)
                e.db.execute("DELETE FROM units WHERE unit='fake.service'")
            if case not in {"base", "unit"}:
                await args[-1]("test")
            if case == "reply":
                collide()
            return "s", {"summary": "result"}, 1

        a = Fake("kimi", reply)
        configure(e, a)
        with patch.object(e, "start"):
            i = e.submit(
                job(kind="task" if case not in {"base", "unit"} else "research")
            )["task_id"]
        # Limit the cost of the deliberately blocking baseline.
        e.db.execute("PRAGMA busy_timeout=350")
        original = trees.snapshot

        def snapshot(*args, **kw):
            result = original(*args, **kw)
            if case == "base":
                loop.call_soon_threadsafe(collide)
            return result

        save = e.save

        def stop(t):
            if case == "restart" and t["status"] == "REVIEW_PENDING":
                raise PowerLoss()
            return save(t)

        err = None
        with (
            patch.object(trees, "snapshot", snapshot),
            patch.object(runtime, "offline", offline),
            patch.object(e, "save", stop),
        ):
            try:
                await e.schedule(i)
            except (sqlite3.Error, PowerLoss) as exc:
                err = type(exc).__name__
        report = {"error": err}
        if start:
            report["tick_ms"] = round(((await tick) - start[0]) * 1000, 2)
            while peer.in_transaction:
                await asyncio.sleep(0.01)
        if case == "restart":
            second = Engine(e.cfg, e.cwd)
            second.providers.adapters = e.providers.adapters
            try:
                await second.recover()
                with patch.object(second, "start", tasks.append):
                    second.providers.tick()
                report["requeued"] = len(tasks)
            finally:
                await second.close()
                second.db.close()
        t = e.get(i)
        report.update(
            status=t["status"],
            commands=commands,
            calls=len(a.calls),
            changed=bool(
                t.get("result_revision") and t.get("base_hash") != t["result_revision"]
            ),
            review_events=e.db.execute(
                "SELECT COUNT(*) FROM events WHERE task_id=? AND event_type='REVIEW_REQUESTED'",
                (i,),
            ).fetchone()[0],
        )
        return report


async def main():
    report = {}
    for case in CASES:
        with tempfile.TemporaryDirectory() as root:
            e = fixture(Path(root))
            try:
                report[case] = await asyncio.wait_for(probe(e, case), 10)
            finally:
                await e.close()
                e.db.close()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    if os.getenv("TEST_ISOLATION") != "1":
        raise SystemExit(77)
    asyncio.run(main())

"""Time a real validation and a competing WAL writer using temporary projects only."""

import argparse
import asyncio
import json
import sqlite3
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from worker import context, dispatch, profiles, skill_release, skill_review, store
from worker import lab_registry as reg

from .test_profiles import add, put
from .test_providers import Fake, configure
from .test_skill_followup import client, execute, setup
from .test_skill_release import reviewed
from .test_skill_review import authority
from .test_system import fixture, job


def running(e):
    configure(e, Fake("codex"))
    with patch.object(e, "start"):
        i = e.submit(
            job(category="testing", provider="codex", required_skills=["physics"])
        )["task_id"]
    t = e.task(i)
    t.update(status="RUNNING", owner="codex", attempts=[{"provider": "codex", "at": 1}])
    e.save(t)
    return t


def writer(path, ready, start):
    with closing(
        sqlite3.connect(
            path.as_uri() + "?mode=rw", uri=True, timeout=4, isolation_level=None
        )
    ) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        ready.set()
        assert start.wait(5)
        begin = time.perf_counter()
        db.execute("BEGIN IMMEDIATE")
        delay = time.perf_counter() - begin
        # A separate registered project writes to the same WAL.
        db.execute("UPDATE registry SET root=root WHERE id='other'")
        assert db.execute("SELECT changes()").fetchone()[0] == 1
        db.commit()
        return delay


async def measure(e, t, p, executor):
    begin = time.perf_counter()
    assert context.matches_selection(e, p, t["profile"], "codex")
    validate = time.perf_counter() - begin
    start, ready = threading.Event(), threading.Event()
    peer = executor.submit(writer, e.root / "state.sqlite", ready, start)
    assert ready.wait(5)
    original = store.immediate_writer
    held = []

    @contextmanager
    def watch(engine):
        with original(engine):
            acquired = time.perf_counter()
            start.set()
            yield
        held.append(time.perf_counter() - acquired)

    with patch.object(store, "immediate_writer", watch):
        begin = time.perf_counter()
        async with dispatch.publication(e, t):
            pass
        publish = time.perf_counter() - begin
    assert len(held) == 1
    return {
        "validate": validate,
        "publication": publish,
        "held": held[0],
        "peer": peer.result(timeout=5),
    }


async def read_task(e, seen):
    # The heartbeat runs in the same event loop as the in-process MCP client.
    delay = []

    async def beat():
        while True:
            start = time.perf_counter()
            await asyncio.sleep(0.01)
            delay.append(max(0, time.perf_counter() - start - 0.01))

    timer = asyncio.create_task(beat())
    try:
        await asyncio.sleep(0)
        begin = time.perf_counter()
        cpu = time.process_time()
        t = await execute(e)
        elapsed = time.perf_counter() - begin
        used = time.process_time() - cpu
        assert t["task_id"] not in seen and len(t["attempts"]) == 1
        seen.add(t["task_id"])
        assert t["profile"]["skill_versions"]["codex"]
        attempt = t["attempts"][0]
        assert set(attempt["inspection"]["skills_read"]) == {"physics", "verify"}
        assert len(attempt["inspection"]["files_read"]) == 2
        await asyncio.sleep(0.012)
        return {
            "elapsed": elapsed,
            "process_cpu": used,
            "longest_tick_delay": max(delay),
        }
    finally:
        timer.cancel()
        await asyncio.gather(timer, return_exceptions=True)


async def pilot(n=10, *, tasks=False):
    with (
        tempfile.TemporaryDirectory() as d,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        e = fixture(Path(d))
        try:
            setup(e)
            add(e, "other")
            put(e, "other")
            pub, key = authority(e)
            with patch.object(skill_review, "PUBLIC", pub.parent):
                async with client(e) as c:
                    _, raw = await reviewed(e, c, key)
                    skill_release.activate(e, "demo", raw, reg.sha(raw))
                    if tasks:
                        seen = set()
                        await read_task(e, seen)
                        rows = [await read_task(e, seen) for _ in range(n)]
                    else:
                        p = profiles.stored(e, "demo")[1]
                        t = running(e)
                        assert t["profile"]["skill_versions"]["codex"]
                        await measure(e, t, p, executor)
                        rows = [await measure(e, t, p, executor) for _ in range(n)]
                    print(
                        json.dumps(
                            {
                                "samples": n,
                                "median_ms": {
                                    k: round(
                                        statistics.median(r[k] for r in rows) * 1000, 2
                                    )
                                    for k in rows[0]
                                },
                            }
                        )
                    )
        finally:
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        action="store_true",
        help="Measure full static reads using a test adapter",
    )
    args = parser.parse_args()
    asyncio.run(pilot(n=3 if args.tasks else 10, tasks=args.tasks))

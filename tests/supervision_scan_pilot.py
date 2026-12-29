"""Loop delay and active supervision cost on a disposable mixed WAL history."""

import argparse
import asyncio
import json
import resource
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

from worker import supervision

from .routing_history_pilot import database_bytes
from .test_system import fixture


def history(count, size, rated=False):
    payload = "x" * size
    for i in range(count):
        ident = f"{i:032x}"
        body = {
            "task_id": ident,
            "project": "demo",
            "status": ("COMPLETED", "APPLIED", "REJECTED", "FAILED")[i % 4],
            "kind": "task",
            "owner": "kimi",
            "phase": "task",
            "summary": payload,
        }
        if i % 500 == 1:
            body.update(
                kind="analyze",
                status="COMPLETED",
                owner="kimi",
                attempts=[{"provider": "kimi"}],
            )
        if i % 500 == 2:
            body.update(status="REVIEW_PENDING", authors=["kimi"], cleaned=True)
        if rated:
            body.update(
                status="COMPLETED",
                kind="analyze",
                phase="analyze",
                attempts=[{"provider": "kimi", "failed": False, "end": 10}],
            )
            body.pop("cleaned", None)
            body["operator_rating"] = {"stamp": supervision.stamp(body), "value": 1}
        if i == 0:
            body.update(status="RUNNING", owner="kimi")
        yield ident, "demo", json.dumps(body)


def unreviewed(seed, count, size):
    body = dict(seed, summary="x" * size)
    for i in range(count):
        body["task_id"] = f"{i:032x}"
        yield body["task_id"], body["project"], json.dumps(body)


async def measure(e, count, size, deferred, rated, backlog=False, occupied=False):
    if deferred:
        e.db.execute("DROP INDEX IF EXISTS jobs_supervision")
    e.daemon = e.cfg.codex_supervision = True
    if backlog:
        from .test_supervision_scan import code, enable

        enable(e)
        seed = code(e, count)
        e.db.execute("DELETE FROM jobs WHERE id=?", (seed["task_id"],))
        rows = unreviewed(seed, count, size)
    else:
        rows = history(count, size, rated)
    start_bytes = database_bytes(e.db)
    started = time.perf_counter()
    with e.transaction():
        e.db.executemany("INSERT INTO jobs VALUES (?,?,?)", rows)
        if occupied:
            from .test_routing_history import add

            add(
                e,
                count + 1,
                status="RUNNING",
                owner="codex",
                advisory={"source": "pending"},
            )
    insert = 1000 * (time.perf_counter() - started)
    size_bytes = database_bytes(e.db) - start_bytes
    e.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    async def once():
        if hasattr(supervision, "tick_async"):
            await supervision.tick_async(e)
        else:
            supervision.tick(e)

    async def pulse(gaps):
        prev = time.perf_counter()
        while True:
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            gaps.append((now - prev) * 1000)
            prev = now

    wall, cpu, delay = [], [], []
    with (
        patch.object(
            e, "submit", side_effect=None if backlog else AssertionError
        ) as send,
        patch.object(e, "start", side_effect=AssertionError),
    ):
        await once()
        for _ in range(7):
            gaps = []
            timer = asyncio.create_task(pulse(gaps))
            await asyncio.sleep(0)
            t = time.perf_counter()
            c = time.process_time()
            await once()
            cpu.append((time.process_time() - c) * 1000)
            wall.append((time.perf_counter() - t) * 1000)
            await asyncio.sleep(0.005)
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
            delay.append(max(gaps))
        peak = None
        if backlog:
            # One extra pass outside timing so allocation tracing cannot bias latency.
            tracemalloc.start()
            try:
                await once()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert send.call_count == (0 if occupied else 9)
            assert all(
                call.kwargs["advisory"]["source"] == f"{count - 1:032x}"
                for call in send.call_args_list
            )
    assert not e.live and e.supervision_state == "observing"
    return {
        "rows": count,
        "size": size,
        "deferred": deferred,
        "rated": rated,
        "backlog": backlog,
        "occupied": occupied,
        "traced_bytes": peak,
        "insert_ms": round(insert, 3),
        "db_bytes": size_bytes,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **{
            key: round(statistics.median(xs), 3)
            for key, xs in (("wall_ms", wall), ("cpu_ms", cpu), ("pulse_max_ms", delay))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deferred", action="store_true")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--rated", action="store_true")
    cases.add_argument("--backlog", type=int, choices=[2000, 20000, 50000])
    parser.add_argument("--occupied", action="store_true")
    args = parser.parse_args()
    if args.occupied and not args.backlog:
        parser.error("--occupied requires --backlog")
    with tempfile.TemporaryDirectory() as work:
        engine = fixture(Path(work))
        try:
            print(
                json.dumps(
                    asyncio.run(
                        measure(
                            engine,
                            args.backlog or 20000,
                            256 if args.backlog else 4096,
                            args.deferred,
                            args.rated,
                            bool(args.backlog),
                            args.occupied,
                        )
                    )
                )
            )
        finally:
            engine.db.close()

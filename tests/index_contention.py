"""Measure simultaneous Atlas controls and background finalization under WAL churn."""

import argparse
import asyncio
import json
import os
import resource
import sqlite3
import tempfile
import time
from contextlib import asynccontextmanager, closing, contextmanager, suppress
from pathlib import Path
from unittest.mock import patch

import httpx

from worker import atlas, center, ipc
from worker import index_versions as iv
from worker.policy import require

from .index_latency import observe
from .test_index_contention import OTHER, projects
from .test_index_fence import encoder, unrelated
from .test_index_versions import CASES, PID
from .test_memory import vector
from .test_rag_reports import client, pair
from .test_system import fixture


@contextmanager
def durations(measured, cpu, sample):
    original = iv.immediate
    begin = iv.begin

    def copying(*args, **kwargs):
        start = time.perf_counter()
        result = begin(*args, **kwargs)
        sample("initialize_variant", start, time.perf_counter())
        return result

    @contextmanager
    def timed(e):
        start = time.perf_counter()
        thread = time.thread_time()
        try:
            with original(e):
                yield
                finish = time.perf_counter()
            sample("commit_and_exit", finish, time.perf_counter())
        finally:
            measured.append(round((time.perf_counter() - start) * 1000, 2))
            cpu.append(round((time.thread_time() - thread) * 1000, 2))

    with patch.object(iv, "immediate", timed), patch.object(iv, "begin", copying):
        yield


def pulse_cost(e, iterations):
    """Count real SQLite changes for identical old and new intervals, no sleeps."""
    output = {}
    with closing(sqlite3.connect(e.root / "state.sqlite")) as watcher:
        for mode in ("legacy", "process_and_commit"):
            # Equal steady-state start. Exclude synthetic traffic and setup.
            e.db.execute("DELETE FROM heartbeat")
            e.db.execute("INSERT INTO heartbeat VALUES(?,0)", (os.getpid(),))
            e.daemon_beat = None
            changes = e.db.total_changes
            invalidated = 0
            elapsed = []
            for tick in range(iterations):
                before = watcher.execute("PRAGMA data_version").fetchone()[0]
                start = time.perf_counter()
                if mode == "legacy":
                    e.db.execute("DELETE FROM heartbeat")
                    e.db.execute(
                        "INSERT INTO heartbeat VALUES(?,?)", (os.getpid(), time.time())
                    )
                else:
                    ipc.pulse(e, lambda tick=tick: tick * 4)
                elapsed.append((time.perf_counter() - start) * 1000)
                invalidated += (
                    watcher.execute("PRAGMA data_version").fetchone()[0] != before
                )
            output[mode] = {
                "pulses": iterations,
                "changed_rows": e.db.total_changes - changes,
                "invalidated_samples": invalidated,
                "wall_ms": round(sum(elapsed), 3),
                "max_ms": round(max(elapsed), 3),
            }
    e.daemon_beat = None
    return output


@asynccontextmanager
async def monitor(e, live):
    if not live:
        async with client(e) as c:
            yield c
        return
    with patch.object(center, "load", return_value=e.cfg):
        app = center.app_for(e, live=True)
        async with httpx.AsyncClient(
            base_url=center.ORIGIN,
            headers={"origin": center.ORIGIN},
            transport=httpx.ASGITransport(app=app),
        ) as c:
            heartbeat = asyncio.create_task(ipc.heartbeat(e))
            try:
                await asyncio.sleep(0)
                require((await c.get("/health")).status_code == 200, "missing beat")
                yield c
            finally:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat


async def run(e, units, interval, *, checkpoint=False, live=False):
    await projects(e)
    revisions = {}
    ids = PID, OTHER
    for pid in ids:
        count = e.db.execute(
            "SELECT COUNT(*) FROM rag_units WHERE project=?", (pid,)
        ).fetchone()[0]
        revisions[pid] = e.db.execute(
            "SELECT revision FROM rag_projects WHERE project=?", (pid,)
        ).fetchone()[0]
        with e.transaction():
            e.db.executemany(
                """INSERT INTO rag_units VALUES(
                ?,'app.py',?,'code',1,1,'extra','[]','[]',?,?)""",
                ((pid, i + 1000, f"{i:064x}", vector()) for i in range(units - count)),
            )
        require(
            e.db.execute(
                "SELECT COUNT(*) FROM rag_units WHERE project=?", (pid,)
            ).fetchone()[0]
            == units,
            "wrong fixture size",
        )

    output = {}
    async with monitor(e, live) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")

        async def change(pid, action):
            if action == "finish":
                return "filled" if await atlas.fill(e, pid) > 0 else "deferred"
            t = iv.trial(e.db, pid) or {}
            op = {
                "action": action,
                "id": t.get("id"),
                "epoch": iv.alias(e.db, pid)[0],
                "confirmed": True,
                "revision": revisions[pid],
                "receipt": t.get("receipt"),
            }
            if action == "evaluate":
                op["cases"] = CASES
            return (await c.post(f"/api/index/{pid}", json=op)).status_code

        async def measure(first, second):
            writes = 0
            status = []
            locks = []
            cpu = []
            slowest_write = 0.0
            origin = time.perf_counter()
            spans = {}
            worst = {}

            def ms(t):
                return round(1000 * (t - origin), 2)

            def span(name, start, end):
                if end - start > spans.get(name, (0, 0, 0))[0]:
                    spans[name] = end - start, start, end

            def probe(deadline, awake, end):
                if end - deadline > worst.get("delay", -1):
                    worst.update(
                        delay=end - deadline, deadline=deadline, awake=awake, end=end
                    )

            with closing(
                sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
            ) as other:

                async def traffic():
                    nonlocal writes, slowest_write
                    while True:
                        await asyncio.sleep(interval / 1000)
                        start = time.perf_counter()
                        unrelated(e)
                        middle = time.perf_counter()
                        other.execute("UPDATE heartbeat SET at=at+1 WHERE pid=0")
                        end = time.perf_counter()
                        span("same_connection", start, middle)
                        span("second_connection", middle, end)
                        slowest_write = max(slowest_write, end - start)
                        writes += 2

                async def pair_actions():
                    status.extend(
                        await asyncio.gather(change(PID, first), change(OTHER, second))
                    )

                noise = asyncio.create_task(traffic())
                try:
                    with durations(locks, cpu, span):
                        times = await observe(c, pair_actions(), sample=probe)
                finally:
                    noise.cancel()
                    await asyncio.gather(noise, return_exceptions=True)
            output[first + "+" + second] = times | {
                "worst_probe_ms": {
                    k: ms(worst[k]) for k in ("deadline", "awake", "end")
                },
                "longest_spans_ms": {
                    key: {
                        "start": ms(start),
                        "end": ms(end),
                        "duration": round(d * 1000, 2),
                    }
                    for key, (d, start, end) in spans.items()
                },
                "writes": writes,
                "status": status,
                "transactions_ms": locks,
                "transaction_cpu_ms": cpu,
                "slowest_pair_ms": round(slowest_write * 1000, 2),
            }
            for pid, action, code in zip(ids, (first, second), status, strict=True):
                # Restore comparable preconditions between stages. Exclude
                # recovery time and requests from the timed traffic window.
                if code not in (200, "filled"):
                    require(
                        code in (409, "deferred")
                        and await change(pid, action) in (200, "filled"),
                        "could not prepare next step",
                    )

        await measure("extend", "extend")
        require(await change(PID, "finish") == "filled", "first background batch")
        maintenance = None
        if checkpoint:
            # Isolated fixture only. Report elapsed work outside the probe window.
            start = time.perf_counter()
            busy, frames, copied = e.db.execute(
                "PRAGMA wal_checkpoint(PASSIVE)"
            ).fetchone()
            maintenance = {
                "busy": busy,
                "frames": frames,
                "copied": copied,
                "wall_ms": round(1000 * (time.perf_counter() - start), 2),
            }
        await measure("evaluate", "finish")
        if maintenance:
            output["evaluate+finish"]["preceding_checkpoint"] = maintenance
        require(await change(OTHER, "evaluate") == 200, "second review")
        await measure("activate", "activate")
        for pid in ids:
            require(iv.trial(e.db, pid)["state"] == "ACTIVE", "not active")
        await measure("rollback", "rollback")
        for pid in ids:
            t = iv.trial(e.db, pid)
            require(
                t["state"] == "ROLLED_BACK" and iv.alias(e.db, pid) == (3, "original"),
                "bad rollback",
            )
            require(
                iv.checksum(e.db, pid, t, complete=True)
                == (t["baseline"], t["candidate"]),
                "lost vectors",
            )
    return output


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=range(1, 10), default=3)
    parser.add_argument(
        "--units",
        type=int,
        choices=range(8, iv.MAX_UNITS + 1),
        default=iv.MAX_UNITS,
        metavar="COUNT",
    )
    parser.add_argument(
        "--interval-ms", type=int, choices=range(5, 501), default=25, metavar="MS"
    )
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--live-pulse", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("TEST_ISOLATION") == "1", "isolation required")
    runs = []
    pulse_reports = []
    for _ in range(args.rounds):
        with tempfile.TemporaryDirectory() as tmp, encoder():
            e = fixture(Path(tmp))
            try:
                runs.append(
                    await run(
                        e,
                        args.units,
                        args.interval_ms,
                        checkpoint=args.checkpoint,
                        live=args.live_pulse,
                    )
                )
                pulse_reports.append(pulse_cost(e, 32))
            finally:
                await e.close()
                e.db.close()
    print(
        json.dumps(
            {
                "origin": "synthetic-asgi-wal-v3",
                "units_per_project": args.units,
                "interval_ms": args.interval_ms,
                "runs": runs,
                "pulse_reports": pulse_reports,
                "live_pulse": args.live_pulse,
                "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

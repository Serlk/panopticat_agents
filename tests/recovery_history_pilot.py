"""Measure recovery and maintenance separately, only on disposable synthetic jobs."""

import argparse
import asyncio
import json
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path

from worker import task_outputs
from worker.engine import Engine

from .output_history_pilot import rows
from .test_system import fixture


async def measure(count, mode, pairs):
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.register(e.cwd, "demo")
        with e.transaction():
            e.db.executemany("INSERT INTO jobs VALUES(?,?,?)", rows(e, count, mode))
        total = e.db.execute(
            "SELECT sum(length(CAST(body AS BLOB))) FROM jobs"
        ).fetchone()[0]
        for (i,) in e.db.execute("SELECT id FROM jobs"):
            folder = e.folder(i)
            folder.mkdir(mode=0o700)
            if mode != "empty":
                (folder / ("out-" + "a" * 64 + ".txt")).write_bytes(b"x" * 4096)
        orphan = e.folder(f"{1:032x}") / (".output-" + "b" * 32)
        # Exercise the first open on a populated pre-upgrade catalog too.
        e.db.execute("DROP INDEX IF EXISTS jobs_recovery_extra")
        e.db.close()
        ready, complete, cpu, initialized = [], [], [], []
        for n in range(pairs + 1):
            orphan.write_text("expired orphan")
            os.utime(orphan, (1, 1))
            opening = time.perf_counter()
            again = Engine(e.cfg, e.cwd)
            again.daemon = True
            try:
                cpu_start = time.process_time()
                start = time.perf_counter()
                await again.recover()
                elapsed = time.perf_counter() - start
                including_open = round((time.perf_counter() - opening) * 1000, 3)
                if hasattr(task_outputs, "sweep"):
                    await task_outputs.sweep(again)
                if n:
                    initialized.append(including_open)
                    complete.append(round((time.perf_counter() - start) * 1000, 3))
                    ready.append(round(elapsed * 1000, 3))
                    cpu.append(round((time.process_time() - cpu_start) * 1000, 3))
                else:
                    first = including_open
                assert not orphan.exists() and not again.live
            finally:
                await again.close()
                again.db.close()
        return {
            "jobs": count,
            "mode": mode,
            "ledger_bytes": total,
            "first_open_and_recover_ms": first,
            "warm_open_and_recover_median_ms": statistics.median(initialized),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "recovery_ms": ready,
            "total_ms": complete,
            "cpu_ms": cpu,
            "medians_ms": [statistics.median(v) for v in (ready, complete, cpu)],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("linked", "empty", "legacy"))
    parser.add_argument(
        "--jobs", type=int, default=256, choices=range(16, 513), metavar="16..512"
    )
    parser.add_argument("--samples", type=int, default=5, choices=range(1, 16))
    args = parser.parse_args()
    print(json.dumps(asyncio.run(measure(args.jobs, args.mode, args.samples))))

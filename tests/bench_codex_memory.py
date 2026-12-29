"""Synthetic load only. Excludes fixture creation from time and initial DB size."""

import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path

import psutil

from worker.codex_memory import Monitor
from worker.codex_proc import Collector

from .test_codex_proc import linux, process
from .test_system import fixture


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        proc, sys = linux.__wrapped__(Path(tmp))
        for i in range(10):
            pid = 10 + i * 20
            process(proc, pid, "codex", pss=1024**2)
            for child in range(pid + 1, pid + 11):
                process(proc, child, "python", pid, pss=512 * 1024)
        own = psutil.Process()

        def db_size():
            return (
                e.db.execute("PRAGMA page_size").fetchone()[0]
                * e.db.execute("PRAGMA page_count").fetchone()[0]
            )

        before = db_size()
        initial = own.memory_info().rss
        m = Monitor(e, Collector(proc, sys))
        times = []
        rss = []
        origin = int(time.time() // 300) * 300 - 1800
        cpu = time.process_time()
        for i in range(60):
            start = time.perf_counter()
            await m.poll(e, wall=origin + 30 * i, mono=30 * i)
            times.append((time.perf_counter() - start) * 1000)
            assert not m.error and len(m.active) == 10
            assert all(
                len(r["top"]) == 10 and r["tree"]["pss"] == 6 * 1024**2
                for r in m.rows.values()
            )
            rss.append(own.memory_info().rss)
        per_poll = (time.process_time() - cpu) / len(times)
        print(
            json.dumps(
                {
                    "samples": len(times),
                    "cpu_ms": round(per_poll * 1000, 3),
                    "cpu_pct_one_core_at_30s": round(per_poll / 30 * 100, 4),
                    "median_ms": round(statistics.median(times), 2),
                    "p95_ms": round(statistics.quantiles(times, n=20)[18], 2),
                    "rss_initial_kib": initial // 1024,
                    "max_rss_delta_kib": (max(rss) - initial) // 1024,
                    "sqlite_growth_kib": (db_size() - before) // 1024,
                    "counts": dict(
                        e.db.execute(
                            "SELECT rollup,count(*) FROM cm_samples GROUP BY rollup"
                        )
                    ),
                }
            )
        )
        await e.close()
        e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

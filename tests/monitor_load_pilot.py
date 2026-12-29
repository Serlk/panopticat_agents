"""Loopback-free /api/monitor pilot on a private ledger with rated synthetic jobs."""

import argparse
import asyncio
import cProfile
import json
import statistics
import tempfile
import time
from pathlib import Path

from worker import center, supervision

from .test_monitor_history import entry, paired
from .test_system import fixture


def seed(e, count):
    def records():
        for i in range(count):
            job = entry(
                e,
                i + 1,
                kind="analyze",
                phase="analyze",
                status="COMPLETED",
                task=f"Fixture {i}",
                summary=f"Read {i}",
                updated=i + 30,
            )
            job["operator_rating"] = {
                "stamp": supervision.stamp(job),
                "at": 24,
                "value": 1,
            }
            yield job["task_id"], job["project"], json.dumps(job)

    with e.db:
        e.db.executemany("INSERT INTO jobs VALUES(?,?,?)", records())


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, default=2000)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            e.register(e.cwd, "demo")
            seed(e, args.history)
            async with paired(e, center.app_for(e), "control") as client:
                costs = []
                if args.conditional:
                    client.headers["X-Worker-Snapshot"] = "init"
                initial = await client.get("/api/monitor")
                initial.raise_for_status()
                assert len(initial.json()["tasks"]) == args.history
                if args.conditional:
                    client.headers["X-Worker-Snapshot"] = initial.json()[
                        "worker_snapshot"
                    ]
                for _ in range(7):
                    start = time.perf_counter()
                    response = await client.get("/api/monitor")
                    response.raise_for_status()
                    costs.append(round(1000 * (time.perf_counter() - start), 2))
                if args.conditional:
                    assert (
                        response.json()["cards"] == []
                        and "tasks" not in response.json()
                    )
                print(
                    json.dumps(
                        {
                            "jobs": args.history,
                            "bytes": len(response.content),
                            "ms": costs,
                            "median_ms": statistics.median(costs),
                        }
                    )
                )
                if args.profile:
                    import pstats
                    from unittest.mock import patch

                    from worker import monitor_history

                    profiler = cProfile.Profile()
                    render = monitor_history.render
                    with patch.object(
                        monitor_history,
                        "render",
                        lambda *a: profiler.runcall(render, *a),
                    ):
                        (await client.get("/api/monitor")).raise_for_status()
                    pstats.Stats(profiler).strip_dirs().sort_stats(
                        "cumtime"
                    ).print_stats(28)
        finally:
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

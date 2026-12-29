"""Measure /monitor costs of long command histories, on synthetic rows only."""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import center, monitor_history, task_outputs

from .monitor_workers_pilot import Panel
from .test_monitor_history import entry, paired
from .test_system import fixture


def rows(e, count, mode):
    for i in range(count):
        job = entry(e, i + 1, updated=i + 30, artifact_count=0)
        if mode != "empty":
            for n in range(128):
                args = {} if mode == "legacy" else {"event_id": 128 * i + n + 1}
                task_outputs.publish(
                    job,
                    {"sha256": "a" * 64, "bytes": 4096},
                    check=False,
                    before=job["result_revision"],
                    code=0,
                    at=14.0,
                    **args,
                )
                job["artifact_count"] += 1
        yield job["task_id"], "demo", json.dumps(job)


async def measure(count, mode):
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            e.register(e.cwd, "demo")
            with e.transaction():
                e.db.executemany("INSERT INTO jobs VALUES(?,?,?)", rows(e, count, mode))
            sizes = e.db.execute(
                "SELECT sum(length(CAST(body AS BLOB))) FROM jobs"
            ).fetchone()[0]
            async with paired(e, center.app_for(e), "control") as c:
                queries = {
                    "full": "SELECT id,project,body,rowid FROM jobs ORDER BY rowid DESC",
                    "projected": monitor_history.BLOCK_QUERY,
                }
                panels = {k: Panel(c, True) for k in queries}
                samples = {k: [] for k in queries}
                costs = {}
                for n in range(8):
                    for key in list(queries)[:: (-1 if n % 2 else 1)]:
                        panel = panels[key]
                        with patch.object(monitor_history, "BLOCK_QUERY", queries[key]):
                            start = time.perf_counter()
                            reply = await panel.fetch()
                            ms = round(1000 * (time.perf_counter() - start), 2)
                        body = panel.decode(reply)
                        if n:
                            samples[key].append(ms)
                            costs[key] = len(reply.content)
                            assert all("tasks" not in b for b in body["worker_blocks"])
                    assert panels["full"].workers == panels["projected"].workers
                assert len(panels["full"].workers) == count
                assert all(
                    "outputs_v1" not in t
                    and t["artifacts"] == (0 if mode == "empty" else 128)
                    for t in panels["projected"].workers
                )
                return {
                    "mode": mode,
                    "jobs": count,
                    "ledger_bytes": sizes,
                    "wire_bytes": costs,
                    "median_ms": {k: statistics.median(v) for k, v in samples.items()},
                    "samples_ms": samples,
                }
        finally:
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("empty", "legacy", "linked"))
    parser.add_argument(
        "--jobs", type=int, default=256, choices=range(16, 513), metavar="16..512"
    )
    args = parser.parse_args()
    print(json.dumps(asyncio.run(measure(args.jobs, args.mode))))

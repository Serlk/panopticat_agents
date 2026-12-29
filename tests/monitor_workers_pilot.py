"""Measure grouped writes and concurrent dashboard reads on a disposable ledger."""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path

from worker import center

from .monitor_load_pilot import seed
from .test_monitor_history import paired
from .test_system import fixture


class Panel:
    """Independent decoder for parity checks against a full authenticated read."""

    def __init__(self, client, blocks):
        self.client = client
        self.version = "b1" if blocks else "init"
        self.groups = {}
        self.workers = []

    async def fetch(self):
        response = await self.client.get(
            "/api/monitor", headers={"X-Worker-Snapshot": self.version}
        )
        response.raise_for_status()
        return response

    def decode(self, response):
        body = response.json()
        if "worker_blocks" in body:
            groups = {}
            for part in body["worker_blocks"]:
                mark = part["version"]
                assert mark not in groups
                rows = part["tasks"] if "tasks" in part else self.groups[mark]
                assert len(rows) == part["count"]
                groups[mark] = rows
            self.groups = groups
            self.workers = [job for group in groups.values() for job in group]
            self.version = ",".join(["b1", *groups])
        else:
            self.version = body["worker_snapshot"]
            if "tasks" in body:
                self.workers = body["tasks"][: body["worker_count"]]
        assert len(self.workers) == body["worker_count"]
        return body


def save_batch(e, n, keys, *, title=None):
    with e.transaction():
        for key in keys:
            row = e.get(key)
            row.update(
                status="RUNNING", summary=f"Sample {n}", tests=[], result_revision=None
            )
            if title is not None and key == keys[-1]:
                row["task"] = title
            row.pop("operator_rating", None)
            e.save(row)
        if title is None:
            e.emit("LAB_EXAMPLE", project="demo", key=f"sample:{n}")
        else:
            e.emit("TASK_PROGRESS", row, agent="fixture-worker", key=f"progress:{n}")


async def measure(panels):
    loop = asyncio.get_running_loop()
    gaps = []
    start = loop.time()
    previous = start
    reads = asyncio.gather(*(panel.fetch() for panel in panels))
    while not reads.done():
        await asyncio.wait([reads], timeout=0.01)
        now = loop.time()
        gaps.append(now - previous)
        previous = now
    replies = await reads
    return replies, round((loop.time() - start) * 1000, 2), round(max(gaps) * 1000, 2)


async def experiment(e, size, cycles, blocks):
    app = center.app_for(e)
    async with paired(e, app, "control") as admin, paired(e, app, "read") as viewer:
        panels = [Panel(client, blocks) for client in (admin, viewer)]
        initial, initial_ms, _ = await measure(panels)
        for panel, reply in zip(panels, initial, strict=True):
            panel.decode(reply)
            assert bool(panel.groups) == blocks
        elapsed = []
        costs = []
        gaps = []
        keys = [f"{size // 3:032x}", f"{size // 2:032x}"]
        write_time = []
        for n in range(cycles):
            changed = keys + [f"{size - 1 - n:032x}"]
            start = time.perf_counter()
            save_batch(e, n, changed)
            write_time.append(round((time.perf_counter() - start) * 1000, 2))
            replies, ms, gap = await measure(panels)
            elapsed.append(ms)
            gaps.append(gap)
            costs.append(sum(len(reply.content) for reply in replies))
            for panel, response in zip(panels, replies, strict=True):
                body = panel.decode(response)
                assert [row["task_id"] for row in panel.workers[:3]] == changed[::-1]
                assert any(
                    row["event_type"] == "LAB_EXAMPLE" for row in body["events"]
                ) == (panel.client is admin)
                full = await panel.client.get("/api/monitor")
                assert full.json()["tasks"] == panel.workers
        return {
            "blocks": blocks,
            "initial_pair_ms": initial_ms,
            "initial_bytes": sum(len(reply.content) for reply in initial),
            "jobs": size,
            "batches": cycles,
            "verified_snapshots": cycles * 2,
            "total_bytes": sum(costs),
            "pair_ms": elapsed,
            "median_ms": statistics.median(elapsed),
            "peak_tick_gap_ms": max(gaps),
            "median_write_ms": statistics.median(write_time),
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, default=2000)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--blocks", action="store_true")
    args = parser.parse_args()
    if not (128 <= args.history <= 10000 and 1 <= args.cycles <= 32):
        parser.error("use 128..10000 jobs and 1..32 cycles")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            e.register(e.cwd, "demo")
            seed(e, args.history)
            print(
                json.dumps(await experiment(e, args.history, args.cycles, args.blocks))
            )
        finally:
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

"""Disposable multi-project Atlas load. No external traffic or actual encoder."""

import argparse
import asyncio
import itertools
import json
import math
import os
import resource
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import atlas, briefing, lab_workloads, local_order, memory
from worker.engine import client_dir
from worker.policy import require

from .index_contention import monitor
from .test_atlas import setup
from .test_file_view import commit
from .test_memory import fake
from .test_rag_reports import pair
from .test_system import fixture

PROJECTS = ("demo", "second", "third")


def prepare(e, size):
    setup(e)
    for pid in PROJECTS[1:]:
        root = e.cwd.parent / pid
        shutil.copytree(e.cwd, root)
        e.cfg.allowed_projects[pid] = e.cfg.allowed_projects["demo"].model_copy(
            update={"path": str(root)}
        )
        e.register(root, pid)
    for pid in PROJECTS:
        root = e.cfg.allowed_projects[pid].root
        for i in range(size):
            (root / f"unit_{i:04}.py").write_text(
                f"def fixture_{pid}_{i}(): return {i}\n"
            )
        commit(root)
    for provider in e.providers.adapters:
        e.providers.save("provider/" + provider, enabled=False)


def snapshot(e):
    return {
        pid: {
            "files": e.db.execute(
                "SELECT count(*) FROM rag_files WHERE project=? AND state='ready'",
                (pid,),
            ).fetchone()[0],
            "vectors": e.db.execute(
                "SELECT count(*) FROM rag_units WHERE project=? AND length(vector)=1024",
                (pid,),
            ).fetchone()[0],
            "pending": e.db.execute(
                "SELECT count(*) FROM rag_files WHERE project=? AND state='pending'",
                (pid,),
            ).fetchone()[0],
        }
        for pid in PROJECTS
    }


def summary(values):
    require(values, "empty measurement")
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2),
        "max": round(max(values), 2),
    }


async def run(e, seconds, size, delay):
    prepare(e, size)
    packets = {"queries": 0, "index": 0}

    async def device(inputs):
        require(lab_workloads.DEVICE.get() is not None, "missing lease")
        packets[
            "queries" if any(r["task"] == "query" for r in inputs) else "index"
        ] += 1
        await asyncio.sleep(delay)
        return await fake(inputs)

    async def cached():
        return await briefing.lookup(e, "demo", "add", "context", True, 5)

    async def text():
        token = client_dir.set(e.cfg.allowed_projects["second"].root)
        try:
            return await memory.search(
                e,
                "second",
                memory.Search(query="fixture_second_0", semantic=False),
                client=True,
            )
        finally:
            client_dir.reset(token)

    with (
        patch.object(local_order, "battery", return_value=False),
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=device),
    ):
        for pid in PROJECTS:
            await atlas.refresh(e, pid)
        first = await cached()
        require(
            first["mode"] == "NPU" and first["untrusted_matches"], "cold start missing"
        )
        before = snapshot(e)
        require(all(r["pending"] for r in before.values()), "no backlog")
        times = {
            "monitor": [],
            "heartbeat": [],
            "text": [],
            "context": [],
            "loop_gap": [],
        }
        modes = {"CACHE": 0, "NPU": 0}
        samples = []
        start = time.monotonic()
        cpu = time.process_time()
        end = start + seconds

        async def repeated(name, period, call):
            due = start
            while due < end:
                await asyncio.sleep(max(0, due - time.monotonic()))
                tick = time.monotonic()
                await call()
                times[name].append((time.monotonic() - tick) * 1000)
                due += period

        async def tick():
            while time.monotonic() < end:
                now = time.monotonic()
                await asyncio.sleep(0.01)
                times["loop_gap"].append(1000 * (time.monotonic() - now))

        async def reuse():
            out = await cached()
            require(
                out["mode"] in modes
                and out["untrusted_matches"] == first["untrusted_matches"],
                "reference changed",
            )

            modes[out["mode"]] += 1

        async def lexical():
            out = await text()
            require(
                out["mode"] == "TEXT" and out["untrusted_matches"],
                "missing text result",
            )

        async with monitor(e, True) as client:
            await pair(e, client, "control")

            async def dashboard():
                response = await client.get("/api/monitor")
                require(response.status_code == 200, "monitor unavailable")
                out = response.json()
                require(
                    {r["id"] for r in out["projects"]} == set(PROJECTS),
                    "wrong projects",
                )
                data = {
                    row["project"]: {k: row[k] for k in ("ready", "pending", "vectors")}
                    for row in out["rag_usage"]
                }
                require(set(data) == set(PROJECTS), "missing index telemetry")
                samples.append(data)

            async def health():
                require(
                    (await client.get("/health")).status_code == 200, "stale heartbeat"
                )

            async with asyncio.TaskGroup() as group:
                background = [
                    group.create_task(fn(e))
                    for fn in (atlas.monitor, atlas.encode_pending)
                ]
                group.create_task(repeated("context", 5, reuse))
                group.create_task(repeated("text", 7, lexical))
                group.create_task(repeated("monitor", 1, dashboard))
                group.create_task(repeated("heartbeat", 0.5, health))
                group.create_task(tick())
                await asyncio.sleep(max(0, end - time.monotonic()))
                for task in background:
                    task.cancel()
        after = snapshot(e)
        require(
            not lab_workloads.occupied(e, "NPU") and not e.semantic_queue,
            "unreleased workload",
        )
        require(
            e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "state damaged",
        )
        return {
            "seconds": seconds,
            "files_added_per_project": size,
            "synthetic_encoder_ms": delay * 1000,
            "packets": packets,
            "context_modes": modes,
            "before": before,
            "after": after,
            "ms": {k: summary(v) for k, v in times.items()},
            "cpu_seconds": round(time.process_time() - cpu, 3),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "dashboard_updates": sum(a != b for a, b in itertools.pairwise(samples)),
            "all_progressed": all(
                after[p]["vectors"] > before[p]["vectors"] for p in PROJECTS
            ),
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(4, 96, 300, 900), default=96)
    args = parser.parse_args()
    require(os.getenv("TEST_ISOLATION") == "1", "only isolated fixtures")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            print(json.dumps(await run(e, args.seconds, 256, 0.25)))
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

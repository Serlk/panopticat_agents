"""Measure two project clients on one event loop, with disposable Git and SQLite."""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import lab_registry as reg
from worker import skill_release, skill_review
from worker.engine import client_dir
from worker.server import build

from . import test_static_read as reads
from .test_profiles import add, put
from .test_skill_followup import client, execute, setup
from .test_skill_release import reviewed
from .test_skill_review import authority
from .test_system import fixture


def history(e, count, *, same_project=False):
    # Synthetic, unrated reads in the same category as the fixture task.
    pid = "demo" if same_project else "archive"
    if not same_project:
        add(e, pid)
        put(e, pid)
    record = {
        "project": pid,
        "owner": "codex",
        "status": "COMPLETED",
        "tests": [],
        "kind": "analyze",
        "category": "testing",
        "created": 1,
        "updated": 2,
        "attempts": [],
        "history": [],
        "root": str(e.cfg.allowed_projects[pid].root),
        "summary": "x" * 1200,
        "depends_on": [],
    }
    with e.transaction():
        e.db.executemany(
            "INSERT INTO jobs VALUES (?,?,?)",
            (
                (key, pid, json.dumps(dict(record, task_id=key)))
                for key in (f"{i:032x}" for i in range(count))
            ),
        )


async def sample(e, mcp, seen):
    done = asyncio.Event()
    ready = asyncio.Event()
    delays = []

    async def monitor():
        token = client_dir.set(e.cfg.allowed_projects["other"].root)
        try:
            while True:
                due = time.perf_counter() + 0.02
                ready.set()
                await asyncio.sleep(0.02)
                status = (await mcp.call_tool("project_manage", {"action": "status"}))[
                    1
                ]
                delays.append(time.perf_counter() - due)
                assert status["project"] == "other" and not status["skills"]
                if done.is_set():
                    return
        finally:
            client_dir.reset(token)

    timings = {}

    def timed(name, fn):
        def measure(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timings[name] = timings.get(name, 0) + time.perf_counter() - start

        return measure

    observer = asyncio.create_task(monitor())
    try:
        await ready.wait()
        start = time.perf_counter()
        cpu = time.process_time()
        # Reuse the registered tools, as the persistent server does.
        with (
            patch.object(reads, "build", return_value=mcp),
            patch.object(e, "submit", timed("submit", e.submit)),
            patch.object(e, "_reserve", timed("reserve", e._reserve)),
        ):
            t = await execute(e)
        elapsed = time.perf_counter() - start
        used = time.process_time() - cpu
    finally:
        done.set()
        await observer
    assert t["project"] == "demo" and t["task_id"] not in seen
    seen.add(t["task_id"])
    assert len(t["attempts"]) == 1 and t["profile"]["skill_versions"]["codex"]
    inspection = t["attempts"][0]["inspection"]
    assert set(inspection["skills_read"]) == {"physics", "verify"}
    assert set(inspection["files_read"]) == {"app.py", "test_app.py"}
    assert len(delays) > 1
    return {
        **timings,
        "elapsed": elapsed,
        "cpu": used,
        "peer_max": max(delays),
        "peer_requests": len(delays),
    }


async def pilot(count, n=3, *, same_project=False):
    with tempfile.TemporaryDirectory() as d:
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
                    history(e, count, same_project=same_project)
                    mcp, seen = build(e), set()
                    await sample(e, mcp, seen)
                    rows = [await sample(e, mcp, seen) for _ in range(n)]
                    print(
                        json.dumps(
                            {
                                "samples": n,
                                "history": count,
                                "same_project": same_project,
                                "peer_requests": sum(r["peer_requests"] for r in rows),
                                "median_ms": {
                                    k: round(
                                        statistics.median(r[k] for r in rows) * 1000, 2
                                    )
                                    for k in (
                                        "elapsed",
                                        "cpu",
                                        "peer_max",
                                        "submit",
                                        "reserve",
                                    )
                                },
                            }
                        )
                    )
        finally:
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, choices=(0, 1000), default=1000)
    parser.add_argument(
        "--same-project",
        action="store_true",
        help="Put the history in the active project instead of another project",
    )
    args = parser.parse_args()
    asyncio.run(pilot(args.history, same_project=args.same_project))

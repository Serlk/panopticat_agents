"""Isolated native health RPC benchmark. Run with python -m tests.desktop_health_bench."""

import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import ipc

from .test_system import fixture


async def run():
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        e.daemon = True
        sock = Path(d) / "control"
        e.register(e.cwd, "demo")
        try:
            with patch.object(ipc, "address", return_value=sock):
                async with await ipc.listen(e, sock, reload=False):
                    await measure(0, 0)
                    count = 2500
                    events = 30000
                    with e.transaction():
                        e.db.executemany(
                            "INSERT INTO jobs(id,project,body) VALUES(?, 'demo',?)",
                            (
                                (
                                    str(i),
                                    json.dumps(
                                        {"status": "COMPLETED", "marker": "a" * 6144}
                                    ),
                                )
                                for i in range(count)
                            ),
                        )
                        alert = e.emit("REVIEW_REQUESTED")
                        e.db.executemany(
                            "INSERT INTO events(event_type,sanitized_payload) VALUES('TOOL_STARTED',?)",
                            (("{}",) for _ in range(events)),
                        )
                        for i, st in enumerate(
                            ["RUNNING", "QUEUED", "APPLYING", "QUEUED", "FAILED"]
                        ):
                            e.db.execute(
                                "INSERT INTO jobs VALUES(?, 'demo',?)",
                                ("x" + str(i), json.dumps({"status": st})),
                            )
                    await measure(count, events, alert)
        finally:
            e.db.close()


async def measure(completed, events, alert=None):
    actual = []
    for j in range(35):
        before = time.perf_counter_ns()
        data = await ipc.call("desktop_health", {})
        dt = (time.perf_counter_ns() - before) / 1e6
        if (data["active"], data["queued"]) != ((2, 2) if completed else (0, 0)) or (
            alert is not None and data["alerts"] != alert
        ):
            raise RuntimeError("unexpected desktop health")
        if j >= 4:
            actual.append(dt)
    print(
        json.dumps(
            {
                "completed": completed,
                "later_events": events,
                "calls": len(actual),
                "median_ms": round(statistics.median(actual), 3),
                "p95_ms": round(sorted(actual)[29], 3),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(run())

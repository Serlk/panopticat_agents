"""Loopback-free ASGI measurement. Temporary DB, no model or hardware calls."""

import argparse
import asyncio
import hashlib
import json
import resource
import statistics
import tempfile
import time
from pathlib import Path

import httpx

from worker import center

from .test_lab_metrics import task
from .test_system import fixture


def seed(e, n):
    e.register(e.cwd, "demo")
    with e.transaction():
        for i in range(n):
            t = task(
                e,
                i,
                updated=50,
                model="fixture",
                task="test comparison",
                summary="controlled fixture",
                input_bytes=100,
                output_bytes=1,
                criteria=["test" * 384],
                depends_on=[],
                provider="kimi" if i % 2 else "codex",
            )
            e.db.execute(
                "insert into jobs values(?,?,?)", (t["task_id"], "demo", json.dumps(t))
            )
            if i % 2:
                card = {
                    "source": "plan",
                    "created": 1,
                    "updated": 50,
                    "title": "fixture",
                    "history": [],
                    "task_id": "card-" + str(i),
                }
                e.db.execute(
                    "insert into cards values(?,?,?,1,?)",
                    (card["task_id"], "demo", json.dumps(card), t["task_id"]),
                )
            for j in range(10):
                e.emit(
                    ("TURN_STARTED", "TOOL_STARTED", "TURN_COMPLETED", "TASK_STARTED")[
                        j % 4
                    ],
                    source="codex",
                    project="demo",
                    payload={"input_tokens": 10, "output_tokens": 5},
                    at=1 + j,
                )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=int, choices=(100, 1000, 5000))
    n = parser.parse_args().jobs
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        seed(e, n)
        api = center.app_for(e)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url=center.ORIGIN,
            headers={"Origin": center.ORIGIN},
        ) as c:
            code = (await c.post("/api/session", json={})).json()["code"]
            e.pair({"code": code, "role": "control"})
            gaps = []

            async def tick():
                prev = time.perf_counter()
                while True:
                    await asyncio.sleep(0.002)
                    now = time.perf_counter()
                    gaps.append((now - prev) * 1000)
                    prev = now

            timer = asyncio.create_task(tick())
            times = []
            cpu = []
            for i in range(7):
                await asyncio.sleep(0.01)
                if i == 2:
                    gaps.clear()
                then = time.perf_counter()
                start = time.process_time()
                r = await c.get("/api/monitor")
                times.append((time.perf_counter() - then) * 1000)
                cpu.append((time.process_time() - start) * 1000)
                assert r.status_code == 200
                del r
            await asyncio.sleep(0.01)
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
            r = await c.get("/api/monitor")
            o = r.json()
            assert len(o["tasks"]) == n
            keys = [
                "tasks",
                "worker_comparison",
                "rag_usage",
                "model_usage",
                "codex_usage",
                "supervision",
                "request_events",
                "events",
                "rag_advisor",
            ]
            print(
                json.dumps(
                    {
                        "jobs": n,
                        "events": n * 10,
                        "role": "control",
                        "runs": 5,
                        "ms": [round(v, 1) for v in times[2:]],
                        "median": round(statistics.median(times[2:]), 1),
                        "cpu_median": round(statistics.median(cpu[2:]), 1),
                        "longest_tick_ms": round(max(gaps), 1),
                        "max_rss_kib": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                        "response_bytes": len(r.content),
                        "digest": hashlib.sha256(
                            json.dumps({k: o[k] for k in keys}, sort_keys=True).encode()
                        ).hexdigest(),
                    }
                )
            )
        await e.close()
        e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

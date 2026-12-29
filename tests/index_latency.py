"""Measure /health deadlines during real Atlas transitions on disposable SQLite."""

import argparse
import asyncio
import json
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import atlas, local_order, memory
from worker import index_versions as iv
from worker.policy import require

from .test_index_proposals import view
from .test_index_versions import CASES, PID, encode, init, live
from .test_memory import vector
from .test_rag_reports import client, pair
from .test_system import fixture


async def observe(c, operation, *, sample=None):
    # Include the last missed deadline even if a blocking commit just returned.
    results = []
    ready = asyncio.Event()
    stop = asyncio.Event()

    async def pulse():
        while not stop.is_set():
            deadline = time.perf_counter() + 0.005
            ready.set()
            await asyncio.sleep(0.005)
            awake = time.perf_counter()
            response = await c.get("/health")
            require(response.status_code == 200, "health check failed")
            finished = time.perf_counter()
            results.append((finished - deadline) * 1000)
            if sample:
                sample(deadline, awake, finished)

    timer = asyncio.create_task(pulse())
    await ready.wait()
    start = time.perf_counter()
    try:
        await operation
        elapsed = (time.perf_counter() - start) * 1000
    finally:
        stop.set()
        await timer
    return {
        "wall_ms": round(elapsed, 2),
        "probes": len(results),
        "worst_ms": round(max(results), 2),
    }


async def measure(e, units, dense):
    await init(e)
    # Keep real Git-bound missing labels for the last batch. Add controlled
    # already-encoded competitors to exercise the full checksum and copy.
    extra = units - len(live(e))
    with e.transaction():
        if dense:
            # A repeated real label exercises digest fanout. Every live slot
            # changes on switch, with no thousands of fake hardware requests.
            e.db.execute("UPDATE rag_units SET vector=NULL")
            e.db.executemany(
                """INSERT INTO rag_units SELECT project,path,?,kind,line,last,symbol,refs,keywords,digest,NULL
                FROM rag_units WHERE path='app.py' AND seq=(SELECT min(seq) FROM rag_units WHERE path='app.py')""",
                ((i + 1000,) for i in range(extra)),
            )
        else:
            e.db.executemany(
                """INSERT INTO rag_units VALUES(
                'demo','app.py',?,'code',1,1,'extra','[]','[]',?,?)""",
                ((i + 1000, f"{i:064x}", vector()) for i in range(extra)),
            )
    before = live(e)
    require(len(before) == units, "wrong fixture size")
    async with client(e) as c:
        require((await c.get("/health")).status_code == 200, "health offline")
        c.headers["x-csrf"] = await pair(e, c, "control")
        revision = view(e)["revision"]

        async def change(action, **kwargs):
            t = iv.trial(e.db, PID) or {}
            op = {
                "action": action,
                "id": t.get("id"),
                "epoch": iv.alias(e.db, PID)[0],
                "confirmed": True,
                "revision": revision,
                "receipt": t.get("receipt"),
            }
            result = await c.post("/api/index/demo", json=op | kwargs)
            require(result.status_code == 200, "refused " + action)

        async def finish():
            for _ in range(3):
                if iv.trial(e.db, PID)["state"] == "READY":
                    return
                require(await atlas.fill(e, PID) > 0, "no progress")

        await change("propose", proposal=view(e)["token"])
        ident = view(e)["draft"]
        times = {}
        times["plan"] = await observe(c, change("plan", proposal=ident, cases=CASES))
        times["begin"] = await observe(c, change("extend", proposal=ident))
        times["finish"] = await observe(c, finish())
        require(iv.trial(e.db, PID)["state"] == "READY", "incomplete")
        times["evaluate"] = await observe(c, change("evaluate", cases=CASES))
        require(live(e) == before, "premature switch")
        times["activate"] = await observe(c, change("activate"))
        require(
            iv.alias(e.db, PID)[1] == ident and all(v for _, v in live(e)),
            "switch failed",
        )
        times["rollback"] = await observe(c, change("rollback"))
        require(
            iv.alias(e.db, PID)[1] == "original" and live(e) == before,
            "rollback failed",
        )
        return times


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
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("TEST_ISOLATION") == "1", "isolation required")
    runs = []
    for _ in range(args.rounds):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode),
        ):
            e = fixture(Path(tmp))
            try:
                runs.append(await measure(e, args.units, args.dense))
            finally:
                await e.close()
                e.db.close()
    print(
        json.dumps(
            {
                "units": args.units,
                "origin": "synthetic-asgi-control-v2",
                "dense": args.dense,
                "runs": runs,
                "median": {
                    name: {
                        k: round(statistics.median(r[name][k] for r in runs), 2)
                        for k in ("wall_ms", "worst_ms")
                    }
                    for name in runs[0]
                },
                "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

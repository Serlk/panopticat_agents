"""Owner-run paired cache experiment on public synthetic inputs only."""

import argparse
import asyncio
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import cache_trial as ct
from worker import embedding_profiles, lab_workloads, local_order, memory, policy
from worker.store import Store

from .test_system import fixture


def traces():
    # An explicit logical clock for eviction and absolute expiry. No inference.
    for candidate, stride in (("ttl", 7), ("capacity", 1)):
        trial = ct.Trial((), candidate, 0)
        for i in range(120):
            now = stride * i
            group = i % (10 if candidate == "ttl" else 30)
            keys = list(range(8 * group, 8 * group + 8))
            ticket = trial.begin(keys, 0, now)
            trial.settle(ticket, False, now)
        trial.close(now)
        view = trial.view(now)
        print(
            json.dumps(
                {
                    "logical_trace": candidate,
                    "batches": 120,
                    "baseline_misses": view["baseline"]["misses"],
                    "candidate_misses": view["challenger"]["misses"],
                    "lost": view["lost"],
                    "verdict": view["verdict"],
                }
            )
        )


def times(rows):
    times = sorted(rows)
    return {
        "n": len(times),
        "median_ms": round(statistics.median(times), 4),
        "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 4),
    }


async def warm(e, store):
    e.cfg.local_order = True
    e.register(e.cwd, "demo")
    pin, _, git, _ = memory.scope(e, "demo", False)
    rev = memory.head(git)
    docs = [
        {"task": "document", "text": f"Example module {i} handles the file index."}
        for i in range(7)
    ]

    async def lookup():
        return await memory.cached_embed(
            e,
            "demo",
            pin,
            rev,
            "Which module handles the file index?",
            docs,
            scope="panel",
        )

    # Use the installed scheduler's exclusive device lease even though the
    # workload, vector cache, event stream and project are disposable.
    async def scheduled(_, operation, rows):
        return await lease(store, operation, rows)

    lease = lab_workloads.accelerated
    start = time.monotonic()
    with patch.object(lab_workloads, "accelerated", side_effect=scheduled) as calls:
        baseline, hit = await lookup()
        assert calls.await_count == 1 and not hit and len(baseline) == 8
    cold_ms = round(1000 * (time.monotonic() - start), 2)
    timing = [[], []]
    results = []

    def act(action):
        status = ct.snapshot(e, "demo", pin, rev)
        op = ct.Change(
            action=action,
            revision=rev,
            generation=status["generation"],
            confirmed=True,
            candidate="capacity" if action == "start" else None,
        )
        return ct.change(e, "demo", pin, op)

    # Alternating block order; a cache miss here must not trigger more NPU work.
    with patch.object(
        memory, "embed", side_effect=AssertionError("unexpected recomputation")
    ):
        for enabled in (0, 1, 1, 0):
            if enabled:
                act("start")
            for _ in range(64):
                begin = time.perf_counter_ns()
                blobs, cached = await lookup()
                timing[enabled].append((time.perf_counter_ns() - begin) / 1e6)
                assert cached and blobs == baseline
            if enabled:
                result = act("finish")["trial"]
                assert (
                    result["actual_hits"] == 64 * 8
                    and result["baseline"]["misses"] == 8
                )
                assert result["baseline"]["hits"] == 63 * 8 and result["lost"] == 0
                results.append(result["verdict"])
                act("discard")
    print(
        json.dumps(
            {
                "encoder_ms": cold_ms,
                "warm_control": times(timing[0]),
                "warm_observed": times(timing[1]),
                "results": results,
                "confirmed_vectors": len(baseline),
            }
        )
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", action="store_true")
    args = parser.parse_args()
    traces()
    if not args.local_npu:
        return
    if not (os.environ.get("TEST_ISOLATION") == "1" and local_order.present()):
        raise SystemExit("Local NPU and TEST_ISOLATION=1 required")
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        store = Store(policy.load(), existing=True)
        try:
            if not (store.cfg.local_order and embedding_profiles.compatible(store)):
                raise SystemExit("Incompatible encoder")
            await warm(e, store)
        except lab_workloads.Busy:
            raise SystemExit("NPU occupied") from None
        finally:
            await e.close()
            store.db.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

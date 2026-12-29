"""Opt-in timing probe. Real local encoder, disposable synthetic jobs, no cloud."""

import argparse
import asyncio
import hashlib
import json
import os
import resource
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from worker import atlas, lab_workloads, local_order, memory
from worker import semantic_preflight as sp

from .test_experience import persist
from .test_shadow_links import snapshot
from .test_system import fixture


def window(e, first):
    for i in range(1, 47):
        persist(
            e,
            first
            | {
                "task_id": f"{i:032x}",
                "task": f"Inspect search result ordering in module {i:02}",
            },
        )
    assert len(e.all()) == 48


async def mixed(e, *, delay, recent):
    t, first, pin, p = await snapshot(e)
    if recent:
        atlas.interactive(e)
    window(e, first)
    t["task"] = "Check ordering of search results"
    persist(e, t)
    live = t
    ready = asyncio.Event()
    real_send = lab_workloads.sent
    start = time.monotonic()
    cpu = time.process_time()
    frames = []
    vectors = []
    gaps = []

    def now():
        return round((time.monotonic() - start) * 1000, 2)

    def signal(pending):
        real_send(pending)
        frames.append(("sent" if pending else "read", now()))
        if pending:
            ready.set()

    async def pulse():
        while True:
            tick = time.monotonic()
            await asyncio.sleep(0.01)
            gaps.append(max(0, (time.monotonic() - tick) * 1000 - 10))

    real_embed = memory.embed

    async def count(inputs):
        result = await real_embed(inputs)
        vectors.extend((r["text"], v) for r, v in zip(inputs, result, strict=True))
        frames.append((len(inputs), now()))
        return result

    async def foreground():
        await asyncio.wait_for(ready.wait(), 10)
        await asyncio.sleep(delay)
        atlas.interactive(e)
        before = now()
        blobs, cached = await memory.cached_embed(
            e,
            "demo",
            pin,
            t["base_revision"],
            "How are search results sorted?",
            [],
            scope="panel",
        )
        assert not cached and len(blobs) == 1
        return round(now() - before, 2)

    async def background():
        sp.check(e, t)
        checked = now()
        await sp.enrich(e, deepcopy(t), live, pin, p)
        return checked, now()

    timer = asyncio.create_task(pulse())
    try:
        with (
            patch.object(lab_workloads, "sent", signal),
            patch.object(memory, "embed", count),
        ):
            (checked, complete), latency = await asyncio.gather(
                background(), foreground()
            )
        await asyncio.sleep(0.02)
    finally:
        timer.cancel()
        await asyncio.gather(timer, return_exceptions=True)
    assert len(vectors) == 26 and len(dict(vectors)) == 26
    assert [n for n, _ in frames if isinstance(n, int)] == (
        [16, 1, 9] if recent else [25, 1]
    )
    assert (
        len(e.providers.adapters["kimi"].calls) == 1
        and not e.providers.adapters["codex"].calls
    )
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    assert not e.semantic_queue
    report = {
        "recent_search": recent,
        "checked_ms": checked,
        "background_ms": complete,
        "interactive_ms": latency,
        "max_loop_lag_ms": round(max(gaps), 2),
        "cpu_ms": round((time.process_time() - cpu) * 1000, 2),
        "client_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "frames": frames,
        "vectors": len(vectors),
        "matches": len(live["related_reads"]),
        "digest": hashlib.sha256(b"".join(v for _, v in sorted(vectors))).hexdigest(),
    }
    print(json.dumps(report), flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", action="store_true", required=True)
    parser.add_argument("--recent-search", action="store_true")
    args = parser.parse_args()
    if not (
        args.local_npu
        and os.environ.get("TEST_ISOLATION") == "1"
        and local_order.present()
    ):
        raise SystemExit("Local NPU and TEST_ISOLATION=1 required")
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        try:
            await mixed(e, delay=0.1, recent=args.recent_search)
        finally:
            await e.close()


if __name__ == "__main__":
    asyncio.run(main())

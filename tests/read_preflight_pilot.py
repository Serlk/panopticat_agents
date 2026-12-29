"""Measure repeated reads locally using a disposable repository and controlled adapters."""

import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import semantic, supervision, trees

from .test_context_delta import chat
from .test_file_view import commit
from .test_preflight import opt_in
from .test_read_reuse import PART, start
from .test_system import fixture, submit


async def reads(directory, closed):
    e = fixture(directory)
    _, m, ref = start(e)

    async def request(ref):
        return (
            await m.call_tool(
                "project_delegate",
                PART
                | {
                    "expected_revision": trees.head(e.cwd),
                    "category": "source_analysis",
                    "chat_ref": ref,
                    "static_read": True,
                    "closed_inputs": closed,
                },
            )
        )[1]

    # Instrument the same file reads with and without the stronger contract.
    # This fixture records the CLI boundary, it does not emulate model reasoning.
    for agent in ("kimi", "codex"):
        adapter = e.providers.adapters[agent]
        original = adapter.action

        async def record(*args, original=original):
            execute = args[-1]
            if not closed:
                await execute({"tool": "read_file", "path": "app.py"})
                return (
                    "fixture",
                    {"summary": "USEFUL — app.py describes the arithmetic expression."},
                    100,
                )
            return await original(*args)

        adapter.action = record

    results = []
    for i in range(4):
        if i:
            (e.cwd / ("app.py" if i == 3 else "test_app.py")).write_text(
                f"value = {i}\n"
            )
            commit(e.cwd)
            ref = chat(e, turn=str(i))
        before = time.monotonic()
        result = await request(ref)
        elapsed = round((time.monotonic() - before) * 1000, 3)
        if result.get("reuse"):
            results.append(["REUSED", elapsed])
            continue
        task_id = result["task_id"]
        await e.live[task_id]
        assert e.task(task_id)["status"] == "COMPLETED"
        supervision.tick(e)
        review = e.all()[0]
        assert review.get("advisory")
        await e.live[review["task_id"]]
        supervision.tick(e)
        assert e.task(task_id)["codex_rating"]["value"] == 1
        results.append(["RATED", elapsed])
    counts = {
        agent: len(e.providers.adapters[agent].calls) for agent in ("kimi", "codex")
    }
    await e.close()
    return {"results": results, "invocations": counts}


async def preflight(directory):
    e = fixture(directory)
    opt_in(e)
    with patch.object(semantic, "shadow", return_value=None):
        for _ in range(51):
            await submit(e, provider="kimi", kind="research")
    samples = [
        x["sanitized_payload"]
        for x in e.events(limit=1000)
        if x["event_type"] == "TASK_PREFLIGHT"
    ]
    assert len(samples) == 51 and all(x["possible"] for x in samples[1:])
    await e.close()
    ms = [x["ms"] for x in samples]
    return {
        "count": len(ms),
        "median_ms": statistics.median(ms),
        "p95_ms": statistics.quantiles(ms, n=100, method="inclusive")[94],
        "max_examined": max(x["examined"] for x in samples),
    }


async def main():
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        for part in ("ordinary", "closed", "shadow"):
            (path / part).mkdir()
        a = await reads(path / "ordinary", False)
        b = await reads(path / "closed", True)
        assert [x[0] for x in a["results"]] == ["RATED"] * 4
        assert [x[0] for x in b["results"]] == ["RATED", "REUSED", "REUSED", "RATED"]
        c = await preflight(path / "shadow")
        print(json.dumps({"ordinary": a, "closed": b, "preflight": c}))


if __name__ == "__main__":
    asyncio.run(main())

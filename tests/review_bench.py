"""Measure sandboxed Python comparison with deterministic in-memory trees only."""

import asyncio
import base64
import json
import statistics
import time

from worker import lab_risk, trees


def source(count, op):
    code = "".join(f"def example{i}(a,b): return a{op}b\n" for i in range(count))
    return ["100644", base64.b64encode(code.encode()).decode()]


async def measure(files, count):
    before = {f"{i}.py": source(count, "-") for i in range(files)}
    after = {f"{i}.py": source(count, "+") for i in range(files)}
    task = {
        "phase": "task",
        "project": "demo",
        "root": "/fixture",
        "base_hash": trees.digest(before),
        "result_revision": trees.digest(after),
        "changed": trees.changed(before, after),
    }
    durations = []
    coverage = []
    sizes = []
    for _ in range(10):
        start = time.perf_counter_ns()
        evidence = await lab_risk.capture(task, before, after, [])
        durations.append((time.perf_counter_ns() - start) / 1e6)
        lab_risk.attach(task, evidence)
        result = lab_risk.projection(task, set(after))
        coverage.append(result["files"] if result else 0)
        if result:
            assert result["modified"] == count * result["files"]
            assert result["partial"] == (result["files"] != files)
            sizes.append(len(trees.pack(task["review_python"])))
    return {
        "files": files,
        "functions": files * count,
        "runs": len(coverage),
        "complete": coverage.count(files),
        "unavailable": coverage.count(0),
        "partial": len(coverage) - coverage.count(files) - coverage.count(0),
        "min_files": min(coverage),
        "median_ms": round(statistics.median(durations), 2),
        "max_ms": round(max(durations), 2),
        "max_compact_bytes": max(sizes, default=None),
    }


async def measure_calls(files, count):
    """Same fixtures, with header changes and in-scope, unchanged consumers."""
    before = {"api.py": trees.encode(b"def add(x,y): return x+y\n")}
    for i in range(files):
        before[f"sample{i}.py"] = trees.encode(
            b"import api\n" + b"api.add(1,2)\n" * count
        )
    after = before | {"api.py": trees.encode(b"def add(x,y,*,unit): return x+y\n")}
    task = {
        "phase": "task",
        "project": "demo",
        "root": "/fixture",
        "paths": [],
        "history_policy": trees.digest([]),
        "history_binding": "fixture",
        "task_id": "a" * 32,
        "changed": ["api.py"],
        "base_hash": trees.digest(before),
        "result_revision": trees.digest(after),
    }
    times = []
    coverage = []
    complete = 0
    for _ in range(10):
        start = time.perf_counter_ns()
        evidence = await lab_risk.capture(task, before, after, [])
        times.append((time.perf_counter_ns() - start) / 1e6)
        lab_risk.attach(task, evidence)
        facts = lab_risk.assess(
            task,
            {"api.py"},
            peers=[],
            now=0,
            call_policy=lab_risk.call_scope(task, [], False),
        )
        calls = facts.get("calls")
        coverage.append(calls["checked"] if calls else 0)
        if calls:
            assert calls["conflicts"] == calls["checked"] and not calls["uncertain"]
            if not calls["partial"]:
                assert calls["checked"] == files * count
                complete += 1
    return {
        "consumers": files,
        "calls": files * count,
        "complete": complete,
        "unavailable": coverage.count(0),
        "partial": len(times) - complete - coverage.count(0),
        "min_checked": min(coverage),
        "median_ms": round(statistics.median(times), 2),
        "max_ms": round(max(times), 2),
    }


async def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calls", action="store_true", help="Compare direct call shapes"
    )
    if parser.parse_args().calls:
        for files, count in ((1, 1), (32, 64), (1, 2049)):
            print(json.dumps(await measure_calls(files, count)), flush=True)
        return
    for files, count in ((1, 1), (24, 50), (24, 260)):
        print(json.dumps(await measure(files, count)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())

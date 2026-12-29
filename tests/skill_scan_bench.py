"""Reproduce the daily shortlist benchmark with numeric fixtures, never a provider."""

import heapq
import json
import math
import os
import statistics
import time
import tracemalloc

from worker import skill_duplicates as dup
from worker import skill_pair_metrics
from worker.skill_duplicates import MAX_PAIRS, MIN_SCORE, versions


def reference(rows, reviewed=frozenset(), eligible=frozenset(), evidence=None):
    # Rank before truncating. A local-only copy of a digest must not mask
    # a different, permitted source of the same version.
    matches = {}

    def priority(pair):
        local = pair["method"] == "EXACT" or any(
            tuple(pair[k]) not in eligible for k in ("a", "b")
        )
        return (versions(pair) in reviewed, local, -pair["score"], pair["a"], pair["b"])

    for i, (a, va) in enumerate(rows):
        for b, vb in rows[i + 1 :]:
            if a[3] != b[3]:
                continue
            exact = a[2] == b[2]
            if not exact and (va is None or vb is None):
                continue
            score = 1.0 if exact else min(1.0, math.sumprod(va, vb))
            if score < MIN_SCORE:
                continue
            key = tuple(sorted((a[2], b[2])))
            if evidence is not None and not exact:
                evidence.hit(*key)
            pair = {
                "a": a,
                "b": b,
                "score": round(score, 5),
                "method": "EXACT" if exact else "NPU",
            }
            if key not in matches or priority(pair) < priority(matches[key]):
                matches[key] = pair
    selected = heapq.nsmallest(MAX_PAIRS, matches.values(), key=priority)
    if evidence is not None:
        evidence.shortlist = {
            skill_pair_metrics.key(x["a"][2], x["b"][2])
            for x in selected
            if x["method"] == "NPU"
        }
    return selected


def measure():
    """Only ranking. Create rows outside the timed and allocation intervals."""
    for dense in (False, True):
        n = dup.MAX_ITEMS
        records = [
            [f"p{i % 16}", f"x{i:03}", f"{i:064x}", "shared", "pin"] for i in range(n)
        ]
        rows = [
            (r, [float(j == (0 if dense else i)) for j in range(256)])
            for i, r in enumerate(records)
        ]

        def compare(method, records=records, rows=rows, n=n):
            snapshot = skill_pair_metrics.Evidence(0, 0, records, n, MIN_SCORE)
            picked = method(rows, evidence=snapshot)
            return picked, snapshot.passed, snapshot.shortlist

        methods = [reference, dup.compare]
        baseline = compare(reference)
        times = {method: [] for method in methods}
        for _ in range(10):
            for method in methods:
                start = time.perf_counter()
                result = compare(method)
                times[method].append((time.perf_counter() - start) * 1000)
                assert result == baseline
            methods.reverse()
        for method in methods:
            tracemalloc.start()
            try:
                assert compare(method) == baseline
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            print(
                json.dumps(
                    {
                        "dense": dense,
                        "method": method.__name__,
                        "median_ms": round(statistics.median(times[method]), 2),
                        "peak_python_bytes": peak,
                        "vectors": n,
                        "shortlist": len(baseline[0]),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    if os.environ.get("TEST_ISOLATION") != "1":
        raise RuntimeError("Run in test isolation")
    measure()

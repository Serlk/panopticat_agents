"""Measure the SQL lookup and one-time schema cost on generated, untrained rows."""

import json
import math
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path

from worker import lab_jobs as jobs
from worker import lab_registry as reg


def run(count=10000, pairs=25):
    ns = "b" * 64
    spec = {
        "dataset": "sample",
        "version": 1,
        "digest": "a" * 64,
        "method": "linear",
        "epochs": 2,
        "seed": 0,
    }

    def row(n):
        i = f"{n + 1:032x}"
        inputs = spec | {"seed": n}
        body = inputs | {
            "scope": ns,
            "id": i,
            "project": "sample",
            "signature": jobs._signature(inputs, i),
            "status": "COMPLETED",
            "history": [],
        }
        return i, ns, "sample", i, "COMPLETED", n + 1, reg.encode(body).decode()

    with (
        tempfile.TemporaryDirectory() as root,
        closing(sqlite3.connect(Path(root) / "test.sqlite")) as db,
    ):
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(reg.SCHEMA)
        db.execute("DROP INDEX lab_start_inputs_v1")
        with db:
            db.executemany(
                "INSERT INTO lab_runs VALUES(?,?,?,?,?,?,?)", map(row, range(count))
            )

        def used():
            return (
                db.execute("PRAGMA page_count").fetchone()[0]
                - db.execute("PRAGMA freelist_count").fetchone()[0]
            ) * db.execute("PRAGMA page_size").fetchone()[0]

        before = used()
        start = time.perf_counter()
        db.executescript(reg.SCHEMA)
        report = {
            "rows": count,
            "pairs": pairs,
            "sqlite": sqlite3.sqlite_version,
            "build_ms": round(1000 * (time.perf_counter() - start), 3),
            "added_bytes": used() - before,
        }
        scan = jobs.PREVIOUS_START.replace("FROM lab_runs", "FROM lab_runs NOT INDEXED")
        args = (ns, reg.encode(spec).decode())
        queries = {"scan": scan, "indexed": jobs.PREVIOUS_START}
        results = {key: [] for key in queries}
        for n in range(pairs + 1):
            order = list(queries)
            for key in order if n % 2 else order[::-1]:
                t = time.perf_counter()
                hit = db.execute(queries[key], args).fetchone()
                elapsed = 1000 * (time.perf_counter() - t)
                assert hit[0] == row(0)[0]
                if n:
                    results[key].append(elapsed)
        for key, times in results.items():
            report[key] = {
                "median_ms": round(statistics.median(times), 4),
                "p95_ms": round(sorted(times)[math.ceil(0.95 * pairs) - 1], 4),
            }
        return report


if __name__ == "__main__":
    print(json.dumps(run()))

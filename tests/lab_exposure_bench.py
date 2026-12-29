"""Measure reconciliation and reservation reads only on disposable metadata."""

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

from worker import classifier_trial as trial
from worker import lab_registry as reg

from tests.test_lab_pilots import holdout
from tests.test_system import fixture


def measure(n):
    with tempfile.TemporaryDirectory() as where:
        e = fixture(Path(where))
        try:
            e.register(e.cwd, "demo")
            ns = reg.scope(e, "demo")
            holdout(e, 30)

            def add_aliases(start, count):
                e.db.executemany(
                    """INSERT INTO lab_objects SELECT scope,kind,?,version,digest,json_set(body,'$.id',?)
                    FROM lab_objects WHERE scope=? AND kind='dataset' AND id='reference' AND version=1""",
                    (
                        (f"alias{i}", f"alias{i}", ns)
                        for i in range(start, start + count)
                    ),
                )

            with e.transaction():
                add_aliases(0, n - 1)
                e.db.executemany(
                    "INSERT INTO lab_holdouts VALUES(?,?,?)",
                    ((ns, f"rank1:{i:064x}", f"{i // 100:064x}") for i in range(50000)),
                )
            expected = reg.sha(reg.encode([f"rank1:{i:064x}" for i in range(100)]))

            def reconcile():
                if hasattr(trial, "backfill"):
                    with e.transaction():
                        trial.backfill(e, ns, rank=True)
                else:
                    from worker import lab_exposure

                    lab_exposure.prepare(e, "demo", ns, "rerank")
                    with e.transaction():
                        lab_exposure.require_current(e, ns, "rerank")

            def check():
                trial.check_ranking(e, ns, "0" * 64, expected)

            def elapsed(call):
                start = time.perf_counter_ns()
                call()
                return round((time.perf_counter_ns() - start) / 1e6, 4)

            report = {"datasets": n, "reservations": 50000, "verified": 100}
            try:
                report["cold_ms"] = elapsed(reconcile)
                report["warm_median_ms"] = statistics.median(
                    elapsed(reconcile) for _ in range(11)
                )
            except ValueError as exc:
                if str(exc) != "legacy review required":
                    raise
                report["blocked"] = True
            report["check_median_ms"] = statistics.median(
                elapsed(check) for _ in range(11)
            )
            report["sqlite_bytes"] = (
                e.db.execute("PRAGMA page_count").fetchone()[0]
                * e.db.execute("PRAGMA page_size").fetchone()[0]
            )
            if not report.get("blocked"):
                changed = []
                for i in range(11):
                    add_aliases(n + i, 1)
                    changed.append(elapsed(reconcile))
                report["one_new_median_ms"] = statistics.median(changed)
            print(json.dumps(report), flush=True)
        finally:
            e.db.close()


if __name__ == "__main__":
    if os.environ.get("TEST_ISOLATION") != "1":
        raise RuntimeError("test isolation required")
    for n in (500, 513, 4096):
        measure(n)

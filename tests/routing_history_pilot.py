"""Measure scheduler reads and SQLite index overhead with disposable assignments."""

import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import profiles, routing

from .project_concurrency_pilot import history
from .test_profiles import put
from .test_providers import Fake, configure
from .test_system import fixture, job


def database_bytes(db):
    pages = db.execute("PRAGMA page_count").fetchone()[0]
    free = db.execute("PRAGMA freelist_count").fetchone()[0]
    return (pages - free) * db.execute("PRAGMA page_size").fetchone()[0]


def median_ms(fn):
    fn()
    samples = []
    for _ in range(9):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 3)


def measure(e):
    configure(e, Fake("codex"), Fake("kimi"))
    put(e)
    with patch.object(e, "start"):
        ident = e.submit(job(kind="analyze", category="testing", role="researcher"))[
            "task_id"
        ]
    t = e.get(ident)
    p = profiles.stored(e, "demo")[1]
    count = 5000
    before = database_bytes(e.db)
    start = time.perf_counter()
    history(e, count, same_project=True)
    elapsed = time.perf_counter() - start
    size = database_bytes(e.db) - before

    def update():
        with e.transaction():
            e.db.execute("""INSERT OR REPLACE INTO jobs SELECT * FROM jobs
                WHERE rowid IN (SELECT rowid FROM jobs ORDER BY rowid DESC LIMIT 100)""")
            assert e.db.execute("SELECT changes()").fetchone()[0] == 100

    metrics = {
        "choose": median_ms(lambda: e.providers.choose(t)),
        "decide": median_ms(lambda: routing.decide(e, p, "testing")),
        "tick": median_ms(e.providers.tick),
        "rewrite100": median_ms(update),
    }
    assert not e.live and e.get(ident)["status"] == "QUEUED"
    assert not any(a.calls for a in e.providers.adapters.values())
    return {
        "n": count,
        "delta_bytes": size,
        "insert_ms": round(elapsed * 1000, 2),
        "median_ms": metrics,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        try:
            print(json.dumps(measure(e)))
        finally:
            e.db.close()

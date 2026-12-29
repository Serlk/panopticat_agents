"""Measure the first open after a scoped index upgrade on disposable history."""

import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path

from worker import supervision
from worker.engine import Engine
from worker.ipc import reconcile
from worker.routing_scope import Scope

from .routing_history_pilot import database_bytes
from .test_system import fixture

NAMES = ("jobs_scoped_terminal", "jobs_scoped_owner", "jobs_supervision")


def seed(e, rows, payload):
    db = e.db
    for name in NAMES:
        db.execute(f"DROP INDEX IF EXISTS {name}")
    template = json.dumps(
        {
            "status": "COMPLETED",
            "project": "demo",
            "category": "source_analysis",
            "owner": "kimi",
            "history_binding": "a" * 64,
            "history_policy": "b" * 64,
            "summary": "x" * payload,
            "task_id": "TASK_ID",
        }
    )
    with e.transaction():
        db.executemany(
            "INSERT INTO jobs(id,project,body) VALUES (?,'demo',?)",
            (
                (key, template.replace("TASK_ID", key))
                for key in (f"{i:032x}" for i in range(rows))
            ),
        )
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def indexes(db):
    return sum(row[1] in NAMES for row in db.execute("PRAGMA index_list(jobs)"))


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, round((time.perf_counter() - start) * 1000, 3)


def absent_history_ms(store):
    # All rows are from the same category but carry an incompatible binding.
    scope = Scope("demo", "/fixture", "c" * 64, "b" * 64, False)

    def lookup():
        assert store.routing_jobs("demo", "source_analysis", scope=scope) == []

    lookup()
    return statistics.median(timed(lookup)[1] for _ in range(3))


def measure(tmp, rows, payload):
    e = fixture(tmp)
    seed(e, rows, payload)
    cfg = e.cfg
    before = database_bytes(e.db)
    e.db.close()
    cpu = time.process_time()
    start = time.perf_counter()
    store, elapsed = timed(lambda: Engine(cfg, e.cwd))
    store.daemon = True
    with store.lock("orchestrator"):
        asyncio.run(reconcile(store))
    recovered = round(1000 * (time.perf_counter() - start), 3)
    cpu_ms = round(1000 * (time.process_time() - cpu), 3)
    assert not store.live
    result = {
        "rows": rows,
        "payload": payload,
        "db_before": before,
        "open_ms": elapsed,
        "open_recovery_ms": recovered,
        "cpu_ms": cpu_ms,
        "on_open": indexes(store.db),
    }
    result["first_lookup_ms"] = absent_history_ms(store)
    if result["on_open"] < len(NAMES):
        _, result["offline_ms"] = timed(store.build_routing_indexes)
    result["ready_lookup_ms"] = absent_history_ms(store)
    assert indexes(store.db) == len(NAMES)
    assert store.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == rows
    assert store.db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    result["growth"] = database_bytes(store.db) - before
    store.cfg.codex_supervision = True
    store.db.execute(
        "UPDATE options SET config=json_set(config,'$.paused',json('true'))"
    )
    _, result["paused_ms"] = timed(lambda: supervision.tick(store))
    assert store.supervision_state == "paused" and not store.live
    asyncio.run(store.close())
    store.db.close()
    store, result["repeat_ms"] = timed(lambda: Engine(cfg, e.cwd))
    store.db.close()
    return result


if __name__ == "__main__":
    for n, size in ((250, 1200), (5000, 1200), (20000, 4096)):
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(measure(Path(tmp), n, size)), flush=True)

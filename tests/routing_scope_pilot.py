"""Measure selection on disposable mixed history without dispatch or inference."""

import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import profiles, routing, supervision

from .routing_history_pilot import database_bytes
from .test_profiles import put
from .test_providers import Fake, configure
from .test_strata_drafts import setup
from .test_system import fixture, job


def measure(e, count=5000):
    local = setup(e)
    configure(e, Fake("codex"), Fake("kimi"), local)
    put(e)
    request = job(
        kind="analyze", role="researcher", paths=["app.py"], complexity="small"
    )
    with patch.object(e, "start"):
        subject = e.get(e.submit(request)["task_id"])
    profile = profiles.stored(e, "demo")[1]
    record = {
        k: subject[k]
        for k in (
            "project",
            "category",
            "role",
            "kind",
            "root",
            "history_binding",
            "history_policy",
        )
    }
    record.update(
        status="COMPLETED", tests=[], attempts=[], summary="x" * 1200, updated=2
    )
    rows = []
    for i in range(count):
        key = f"{i:032x}"
        fields = record | {"owner": ("kimi", "codex")[i % 2], "task_id": key}
        if i >= count // 2:
            fields["history_binding"] = "former"
        rows.append((key, "demo", json.dumps(fields)))
    before = database_bytes(e.db)
    started = time.perf_counter()
    with e.transaction():
        e.db.executemany("INSERT INTO jobs VALUES (?,?,?)", rows)
    insertion = time.perf_counter() - started
    size = database_bytes(e.db) - before

    def trial():
        assert supervision.local_route(e, request) == "TRIAL"

    def rewrite():
        with e.transaction():
            e.db.execute(
                "INSERT OR REPLACE INTO jobs SELECT * FROM jobs WHERE rowid IN (SELECT rowid FROM jobs ORDER BY rowid DESC LIMIT 100)"
            )

    readings = {}
    for name, run in (
        ("choose", lambda: e.providers.choose(subject)),
        ("decide", lambda: routing.decide(e, profile, subject["category"])),
        ("strata", trial),
        ("rewrite100", rewrite),
    ):
        run()
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            run()
            samples.append(1000 * (time.perf_counter() - start))
        readings[name] = round(statistics.median(samples), 3)
    assert not local.client.calls and not e.live
    return {
        "n": count,
        "growth": size,
        "insert_ms": round(insertion * 1000, 3),
        "median_ms": readings,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        try:
            print(json.dumps(measure(engine)))
        finally:
            engine.db.close()

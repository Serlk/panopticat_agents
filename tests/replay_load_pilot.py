"""Measure dense check history during independent WAL commits on a disposable ledger."""

import asyncio
import json
import sqlite3
import statistics
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from worker import experience as ex
from worker import lab_replay, task_outputs, trees

from .experience_history_pilot import canonical
from .test_monitor_history import entry
from .test_system import fixture


def populate(e, count, commands=128):
    e.register(e.cwd, "demo")
    policy = trees.digest(sorted(e.project("demo").exclude))
    binding = ex.identity(e.cwd)
    links = {}
    with e.transaction():
        for number in range(1, count + 1):
            t = entry(
                e,
                number,
                history_binding=binding,
                history_policy=policy,
                tests=[],
                artifact_count=0,
                history=[[26, "APPLIED", "fixture"]],
            )
            digest = t["result_revision"]
            t["reviewed"] = digest
            for n in range(commands):
                task_outputs.publish(
                    t,
                    {"sha256": "a" * 64, "bytes": 4096},
                    check=False,
                    before=digest,
                    code=0,
                    at=14.0,
                )
                t["artifact_count"] = n + 1
            event = e.emit(
                "TEST_COMPLETED",
                t,
                at=19.0,
                payload={"exit": 0, "replay": {"check": 1, "digest": digest}},
            )
            task_outputs.publish(
                t,
                {"sha256": f"{number:064x}", "bytes": 42},
                check=True,
                before=digest,
                code=0,
                at=19.0,
                event_id=event,
            )
            t["tests"].append({"exit": 0, "at": 19.0, "revision": digest})
            e.db.execute(
                "INSERT INTO jobs VALUES(?,?,?)", (t["task_id"], "demo", json.dumps(t))
            )
            record = task_outputs.linked_record(t, command=False, number=1)
            links[event] = task_outputs.reference(t, record)
    return links


def writer(path, stop):
    commits = []
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)
    ) as db:
        while not stop.wait(0.005):
            start = time.perf_counter()
            count = db.execute(
                """INSERT INTO events SELECT NULL,30,source,agent_id,session_id,
                    project_id,task_id,event_type,severity,sanitized_payload,
                    correlation_id,schema_version,NULL FROM events WHERE event_id=1"""
            ).rowcount
            assert count == 1
            commits.append((start, time.perf_counter()))
    return commits


async def measure(e):
    links = populate(e, 256)
    first = await ex.async_snapshot(e, "demo", before=29, replay={})
    cursor = lab_replay.resume(first["page_cursor"], None)
    assert [r["id"] for r in first["timeline"]] == sorted(links, reverse=True)[:40]
    assert all(r["output"]["ref"] == links[r["id"]] for r in first["timeline"])
    control = canonical(first)
    times, stalls, loads = [], [], []
    stop = threading.Event()
    work = asyncio.create_task(asyncio.to_thread(writer, e.root / "state.sqlite", stop))
    original = lab_replay.scoped_tasks
    windows = []
    page = lab_replay.page

    def track_page(reader, *args):
        start = time.perf_counter()
        in_transaction = reader.db.in_transaction
        result = page(reader, *args)
        if in_transaction and reader.db.in_transaction:
            windows.append((start, time.perf_counter()))
        return result

    async def timed():
        start = time.perf_counter()
        result = await ex.async_snapshot(e, "demo", before=29, replay=cursor)
        times.append(round(1000 * (time.perf_counter() - start), 2))
        return result

    def track(*args):
        found = original(*args)
        loads[-1] += sum("outputs_v1" in job for job in found.values())
        return found

    try:
        with (
            patch.object(lab_replay, "scoped_tasks", track),
            patch.object(lab_replay, "page", track_page),
        ):
            for _ in range(7):
                loads.append(0)
                last = time.perf_counter()
                task = asyncio.create_task(timed())
                gap = 0
                while not task.done():
                    await asyncio.sleep(0.002)
                    now = time.perf_counter()
                    gap = max(gap, now - last)
                    last = now
                result = await task
                stalls.append(round(1000 * gap, 2))
                assert canonical(result) == control
    finally:
        stop.set()
        commits = await work
    assert commits
    return {
        "median_ms": statistics.median(times),
        "max_loop_gap_ms": max(stalls),
        "samples_ms": times,
        "gaps_ms": stalls,
        "full_jobs": loads,
        "commits": len(commits),
        "writes_inside_page_transactions": [
            sum(lo <= start <= end <= hi for start, end in commits)
            for lo, hi in windows
        ],
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        with closing(engine.db):
            print(json.dumps(asyncio.run(measure(engine))))

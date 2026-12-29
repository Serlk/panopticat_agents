"""Measure one frozen, mixed history during late writes. No real project data."""

import asyncio
import json
import math
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path

from worker import experience, lab_registry, lab_replay

from .replay_load_pilot import populate
from .test_replay_load import hold_reader
from .test_system import fixture

COUNT = 2000
BURST = 3200
SIZE = 40


def models(e, at, n):
    scope = lab_registry.scope(e, "demo")
    e.db.executemany(
        """INSERT INTO lab_history(scope,kind,id,version,status,digest,at)
        VALUES(?,'model',?,1,'CANDIDATE',?,?)""",
        ((scope, f"sample-{at}-{k}", "f" * 64, at) for k in range(n)),
    )
    last = e.db.execute("SELECT max(seq) FROM lab_history").fetchone()[0]
    return list(range(-last, -last + n))


async def measure(e):
    links = populate(e, COUNT, 12)
    tasks = sorted(links, reverse=True)
    job = e.get(f"{1:032x}")
    with e.transaction():
        tail = models(e, 19, COUNT)
        header = models(e, 21, SIZE)
    expected = header + tasks + tail

    async def read(cursor):
        return await experience.async_snapshot(
            e, "demo", before=29, limit=SIZE, replay=cursor
        )

    start = time.perf_counter()
    first = await read({})
    assert [r["id"] for r in first["timeline"]] == header
    second = lab_replay.resume(first["next_cursor"], None)
    with e.transaction():
        models(e, 20, BURST)
        for _ in range(BURST):
            e.emit("TASK_STARTED", job, at=20)
    cursor = second
    samples = []
    collected = list(header)
    empty = stale = cleanups = 0
    expired = set()
    # Use a barrier ten times so that a real cleanup commits inside a
    # read-only WAL transaction. Do not count barrier waits as latency.
    while cursor:
        assert len(samples) + empty < 256
        n = len(collected) - SIZE
        if n < COUNT and n % 200 == SIZE and tasks[n] not in expired:
            key = f"{COUNT - n:032x}"
            async with hold_reader(e, read(cursor)) as pending:
                e.cleanup(key)
                expired.add(tasks[n])
                cleanups += 1
            page = pending.result()
            assert page["timeline"][0]["id"] == tasks[n]
        else:
            t = time.perf_counter()
            page = await read(cursor)
            if page["timeline"]:
                samples.append(1000 * (time.perf_counter() - t))
        if not page["timeline"]:
            empty += 1
        for row in page["timeline"]:
            event = row["id"]
            collected.append(event)
            if event in expired:
                stale += int(row["output"]["status"] != "CLEANED")
            elif event > 0:
                assert row["output"]["ref"] == links[event]
        cursor = lab_replay.resume(page.get("next_cursor"), None)
    assert collected == expected and cleanups == 10 and len(samples) == 90
    again = await read(second)
    return {
        "events": len(expected),
        "late_writes": 2 * BURST,
        "pages": 1 + cleanups + empty + len(samples),
        "empty_pages": empty,
        "cleanup_commits": cleanups,
        "stale_actions": stale,
        "second_page_ids_match": [r["id"] for r in again["timeline"]] == tasks[:SIZE],
        "timed_pages": len(samples),
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 2),
        "elapsed_s": round(time.perf_counter() - start, 2),
    }


async def measure_spread(e):
    """Compare the same authorized page with and without the two resume offsets."""
    links = populate(e, SIZE, 12)
    tasks = sorted(links, reverse=True)
    scope = lab_registry.scope(e, "demo")
    with e.transaction():
        # Both ledgers exceed the small prefix optimization even before late writes.
        e.db.executemany(
            "INSERT INTO events(project_id,timestamp,event_type) VALUES('demo',?,'UNSUPPORTED')",
            ((t,) for t in range(100, 4200)),
        )
        models(e, 100, 4100)
        models(e, 17, SIZE)
        header = models(e, 21, SIZE)

    async def read(cursor):
        return await experience.async_snapshot(
            e, "demo", before=29, limit=SIZE, replay=cursor
        )

    start = await read({})
    assert [r["id"] for r in start["timeline"]] == header
    pinned = lab_replay.resume(start["next_cursor"], None)
    control = pinned.copy()
    control.pop("frontier")
    late = 100_000
    with e.transaction():
        e.db.executemany(
            "INSERT INTO events(project_id,timestamp,event_type) VALUES('demo',?,'UNSUPPORTED')",
            ((20 + n / late,) for n in range(late)),
        )
        e.db.executemany(
            """INSERT INTO lab_history(scope,at,kind,id,version,status,digest)
            VALUES(?,?,'model','late',1,'CANDIDATE','')""",
            ((scope, 18 + n / late) for n in range(late)),
        )
    samples = {"control": [], "pinned": []}
    for i in range(-4, 20):
        order = [("control", control), ("pinned", pinned)]
        if i % 2:
            order.reverse()
        for name, cursor in order:
            t = time.perf_counter()
            result = await read(cursor)
            elapsed = 1000 * (time.perf_counter() - t)
            rows = result["timeline"]
            assert [r["id"] for r in rows] == tasks
            assert all(row["output"]["ref"] == links[row["id"]] for row in rows)
            assert result["more"]
            if i >= 0:
                samples[name].append(elapsed)
    return {
        "late_writes": 2 * late,
        "rows_per_page": SIZE,
        "pairs": len(samples["control"]),
        "pinned_faster": sum(
            a < b for a, b in zip(samples["pinned"], samples["control"], strict=True)
        ),
        **{
            name: {
                "median_ms": round(statistics.median(values), 3),
                "p95_ms": round(sorted(values)[18], 3),
            }
            for name, values in samples.items()
        },
    }


def measure_index():
    """Isolate the timestamp index from Git, receipts, cursors and the UI."""
    import sqlite3

    from worker import history_window

    with (
        tempfile.TemporaryDirectory() as tmp,
        closing(sqlite3.connect(Path(tmp) / "events.sqlite")) as db,
    ):
        db.executescript("""PRAGMA journal_mode=WAL;
        CREATE TABLE events(event_id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp REAL,project_id TEXT,sanitized_payload TEXT);
        CREATE INDEX replay_events ON events(project_id,timestamp,event_id);""")
        for count in (1000, 10000, 50000, 200000):
            for kind in ("same", "distinct"):
                with db:
                    db.execute("DELETE FROM events")
                    insert = "INSERT INTO events VALUES(NULL,?,'demo','{}')"
                    db.executemany(insert, ((i,) for i in range(1000)))
                    high = db.execute("SELECT max(event_id) FROM events").fetchone()[0]
                    db.executemany(
                        insert,
                        ((2000 if kind == "same" else 2000 + i,) for i in range(count)),
                    )

                def read(high=high):
                    rows = history_window.rows(
                        db,
                        history_window.EVENTS,
                        "event_id,timestamp,sanitized_payload",
                        (),
                        "demo",
                        1e7,
                        history_window.MAX_KEY,
                        161,
                        high,
                    )
                    assert [r[0] for r in rows] == list(range(high, high - 161, -1))

                for _ in range(3):
                    read()
                times = []
                for _ in range(20):
                    t = time.perf_counter()
                    read()
                    times.append((time.perf_counter() - t) * 1000)
                yield {
                    "late_writes": count,
                    "timestamps": kind,
                    "median_ms": round(statistics.median(times), 3),
                    "p95_ms": round(sorted(times)[18], 3),
                }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--spread",
        action="store_true",
        help="Compare resume positions on distinct late timestamps",
    )
    mode.add_argument(
        "--index",
        action="store_true",
        help="Measure late inserts with the same or distinct timestamps",
    )
    args = parser.parse_args()
    if args.index:
        print(json.dumps(list(measure_index())))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            engine = fixture(Path(tmp))
            with closing(engine.db):
                pilot = measure_spread if args.spread else measure
                print(json.dumps(asyncio.run(pilot(engine))))

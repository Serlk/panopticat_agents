"""Alternate full and projected reads against one immutable disposable ledger."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import experience as ex
from worker import lab_replay

from .output_history_pilot import rows
from .test_system import fixture

ORIGINAL = """SELECT id,body FROM jobs WHERE project=? AND json_extract(body,'$.root')=?
        AND json_extract(body,'$.created')<=? ORDER BY json_extract(body,'$.created') DESC, id DESC LIMIT ?"""


def canonical(value):
    """Match cursor positions and bindings, not randomized encrypted frames."""
    if isinstance(value, dict):
        return {
            key: lab_replay.resume(item, None)
            if key.endswith("_cursor")
            else canonical(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def populate(e, count, mode):
    e.register(e.cwd, "demo")
    with e.transaction():
        for key, pid, body in rows(e, count, mode):
            t = json.loads(body)
            t.update(
                reviewed=t["result_revision"], history=[[26, "APPLIED", "fixture"]]
            )
            e.db.execute("INSERT INTO jobs VALUES(?,?,?)", (key, pid, json.dumps(t)))
            if int(key, 16) % 4 == 0:
                e.emit("TASK_COMPLETED", t, at=27)


def compare(e, state, observed, count):
    durations = {"full": [], "projected": []}
    sizes = {}
    first = None
    for n in range(count + 1):
        for label in list(durations)[:: (-1 if n % 2 else 1)]:
            full = label == "full"
            query = ORIGINAL if full else ex.EXPERIENCE_ROWS
            with (
                patch.object(ex, "EXPERIENCE_ROWS", query),
                patch.object(
                    lab_replay,
                    "SUMMARY_BODY",
                    "body" if full else lab_replay.SUMMARY_BODY,
                ),
            ):
                start = time.perf_counter()
                result = ex.projection(e, "demo", state, observed)
                elapsed = round((time.perf_counter() - start) * 1000, 3)
                if n:
                    durations[label].append(elapsed)
                if label not in sizes:
                    sizes[label] = sum(
                        len(raw.encode())
                        for _, raw in e.db.execute(
                            query,
                            (
                                "demo",
                                str(state["root"]),
                                state["cutoff"],
                                ex.MAX_TASKS + 1,
                            ),
                        )
                    )
            current = canonical(result)
            if first is None:
                first = current
            assert current == first, "projection changed"
    return {
        "selected_body_bytes": sizes,
        "median_ms": {k: statistics.median(v) for k, v in durations.items()},
        "samples_ms": durations,
        "entries": len(first["entries"]),
        "events": len(first["timeline"]),
    }


def measure(jobs, mode):
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            populate(e, jobs, mode)
            state = ex.request(e, "demo", None, 40)
            state.update(replay={}, historical=False)
            result = compare(e, state, ex.read_git(state, "demo"), 7)
            assert result["entries"] == 40 and result["events"] == 40
            return {"jobs": jobs, "mode": mode, **result}
        finally:
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("empty", "linked", "legacy"))
    parser.add_argument(
        "--jobs", type=int, default=256, choices=range(160, 513), metavar="160..512"
    )
    args = parser.parse_args()
    print(json.dumps(measure(args.jobs, args.mode)))

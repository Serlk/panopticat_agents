"""Measure the local control route on two synthetic 60 KiB Git documents."""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import center

from .test_decision_compare import get, refs
from .test_decision_history import save
from .test_monitor_history import paired
from .test_system import fixture


def document(letter):
    return "## Decision\nstable\n## Rationale\n" + (letter * 95 + "\n") * 639


async def run(reviewed=False, renamed=False):
    if renamed:
        reviewed = True
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("worker.cloud.home", return_value=Path(tmp)),
    ):
        engine = fixture(Path(tmp))
        try:
            first, last = document("a"), document("b")
            if reviewed:
                from .test_decision_evidence import integrate

                first = first.replace("a" * 14, "original prose", 1)
                last = first.replace("original prose", "reviewed prose")
                save(engine, first)
                await integrate(engine)
            else:
                save(engine, first)
                save(engine, last, 1)
            pid = "demo"
            if renamed:
                from worker import experience, lab_replay

                from .test_decision_rename import rename

                pid = "renamed"
                rename(engine, "demo", pid)
                page = await experience.async_snapshot(engine, pid, replay={})
                new = page["decisions"][0]["decision_cursor"]
                entry = [
                    row for row in page["timeline"] if row["event"] == "PROFILE_UPDATED"
                ][-1]
                replay = lab_replay.resume(entry["event_cursor"], None)
                past = await experience.async_snapshot(
                    engine, pid, before=replay["before"], replay=replay
                )
                old = past["decisions"][0]["decision_cursor"]
            else:
                old, new = await refs(engine)
            times = {"previous": [], "pinned": []}
            if reviewed:
                times["check"] = []
            sizes = set()
            async with paired(engine, center.app_for(engine), "control") as client:
                for i in range(24):
                    order = ("pinned", "previous") if i % 2 else ("previous", "pinned")
                    for kind in order:
                        start = time.perf_counter_ns()
                        if renamed:
                            headers = {"X-Decision-Reference": new}
                            if kind == "pinned":
                                headers["X-Decision-Baseline"] = old
                            response = await client.get(
                                f"/api/lab/{pid}/decision-comparison", headers=headers
                            )
                        else:
                            response = await get(
                                client, new, old if kind == "pinned" else None
                            )
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        response.raise_for_status()
                        data = response.json()
                        assert [row["change"] for row in data["sections"]] == [
                            "UNCHANGED",
                            "CHANGED",
                        ]
                        assert ("evidence" in data["after"]) is reviewed
                        assert b"stable" not in response.content
                        assert b"reviewed prose" not in response.content
                        if i >= 4:
                            times[kind].append(elapsed)
                            sizes.add(len(response.content))
                    if reviewed:
                        link = data["after"]["evidence"]["output"]
                        start = time.perf_counter_ns()
                        log = await client.get(
                            f"/api/lab/{pid}/output/{link['event']}",
                            headers={"X-Output-Reference": link["ref"]},
                        )
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        log.raise_for_status()
                        assert log.json()["status"] == "VERIFIED"
                        assert log.json()["artifact"]["event_id"] == link["event"]
                        if i >= 4:
                            times["check"].append(elapsed)
            print(
                json.dumps(
                    {
                        "reviewed": reviewed,
                        "renamed": renamed,
                        "input_bytes": len(first.encode()) + len(last.encode()),
                        "response_bytes": sorted(sizes),
                        "ms": {
                            k: {
                                "n": len(t),
                                "median": round(statistics.median(t), 2),
                                "p95": round(sorted(t)[18], 2),
                            }
                            for k, t in times.items()
                        },
                    }
                )
            )
        finally:
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="Exercise an actual gate and Git integration on a synthetic fixture.",
    )
    parser.add_argument(
        "--renamed",
        action="store_true",
        help="Reopen the original independent check after a project rename.",
    )
    args = parser.parse_args()
    asyncio.run(run(args.reviewed, args.renamed))

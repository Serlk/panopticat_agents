"""Measure NPU release and recovery with a second SQLite writer and no device."""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from worker import lab_workloads as hw
from worker.policy import require

from .test_system import fixture


async def probe(e, other, case):
    released = asyncio.Event()
    entered = asyncio.Event()
    packets = 0

    def writing():
        other.execute("BEGIN IMMEDIATE")
        asyncio.get_running_loop().call_later(0.12, unlock)
        entered.set()

    def unlock():
        other.rollback()
        released.set()

    async def operation(_):
        nonlocal packets
        packets += 1
        hw.sent(True)
        if case == "cancel":
            writing()
            raise asyncio.CancelledError
        hw.sent(False)
        writing()
        return "ack"

    async def beat():
        await entered.wait()
        await asyncio.sleep(0.015)
        return time.monotonic()

    if case == "recovery":
        token = hw.claim(e, "device-NPU", "NPU", "EMBEDDINGS", "fixture")
        hw.release(e, token, uncertain=True)

    async def drained(_):
        writing()
        return True

    tick = asyncio.create_task(beat())
    start = time.monotonic()
    with patch.object(hw, "encoder_drained", new=drained):
        try:
            if case == "recovery":
                await hw.reconcile(e)
                outcome = "reconciled"
            else:
                outcome = await hw.accelerated(e, operation, None)
        except asyncio.CancelledError:
            outcome = "cancelled"
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 255 != sqlite3.SQLITE_BUSY:
                raise
            outcome = "sqlite_busy"
    elapsed = time.monotonic() - start
    require(entered.is_set(), "writer not acquired")
    require(hw.occupied(e, "NPU"), "lost fence during write")
    first = await tick
    await released.wait()
    with patch.object(hw, "encoder_drained", return_value=False):
        await hw.reconcile(e)
    after = e.db.execute(
        "SELECT state FROM lab_workloads WHERE device='NPU'"
    ).fetchone()
    require(not e.db.in_transaction, "incomplete transaction")
    return {
        "outcome": outcome,
        "calls": packets,
        "return_ms": round(elapsed * 1000, 2),
        "tick_ms": round((first - start) * 1000, 2),
        "after_retry": after[0] if after else "FREE",
    }


async def main():
    require(os.getenv("TEST_ISOLATION") == "1", "only temporary fixtures")
    report = {"writer_ms": 120, "timer_ms": 15, "device": "synthetic"}
    for case in ("success", "cancel", "recovery"):
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(Path(tmp))
            try:
                with closing(
                    sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
                ) as other:
                    require(
                        other.execute("PRAGMA journal_mode").fetchone()[0] == "wal",
                        "WAL required",
                    )
                    report[case] = await probe(e, other, case)
            finally:
                await e.close()
                e.db.close()
    print(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(main())

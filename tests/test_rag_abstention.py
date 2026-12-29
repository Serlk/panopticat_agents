"""Disjoint negative controls and held-out comparisons on isolated fixtures."""

import math
import struct
import threading
from unittest.mock import patch

import pytest

from worker import local_order, memory
from worker import rag_abstention as abstain
from worker import rag_compare as rc

from .test_rag_compare import init, replay
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def point(x, y):
    return struct.pack("<256f", x, y, math.sqrt(1 - x * x - y * y), *([0.0] * 253))


async def sample(e):
    op = await init(e)
    op.cases[0] = rc.Question(query="zebraunique", relevance={"timing.py": 3})
    op.cases.append(rc.Question(query="unrelatedunknown", no_answer=True, relevance={}))
    op.calibration = [f"unrelatedcontrol{i}" for i in range(9)]
    return op


async def encode(batch):
    return [
        point(0.43, 0.04) if r["text"] == "zebraunique" else point(0.2, 0.14)
        for r in batch
    ]


@host
@run
async def test_rescue_only_empty(e):
    op = await sample(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode) as calls,
    ):
        report = await replay(e, op)
        assert calls.await_count == 1 and len(calls.await_args.args[0]) == 12
        summary = report["calibration"]
        assert summary["recovered"] == summary["abstained"] == 1
        assert summary["added_false_hits"] == summary["wrong_expansions"] == 0
        assert report["arms"]["calibrated"]["scores"]["mrr"] == 1
        assert "unrelated" not in repr(report)
        legacy = await replay(e, op.model_copy(update={"calibration": []}))
        assert legacy["calibration"] is None and set(legacy["arms"]) == set(rc.ARMS)
        assert all(
            legacy["arms"][a]["scores"] == report["arms"][a]["scores"] for a in rc.ARMS
        )


@host
@run
async def test_disjoint_controls_before_embedding(e):
    op = await sample(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode) as calls,
    ):
        for bad in [
            " ＺebraUNIQUE ",
            "unrelatedcontrol1",
            "   ",
            "password=synthetic-fixture",
        ]:
            op.calibration[0] = bad
            with pytest.raises(ValueError):
                await replay(e, op)
        op.calibration[0] = "different"
        with pytest.raises(ValueError):
            await replay(e, op.model_copy(update={"cases": op.cases[:2]}))
        with pytest.raises(ValueError):
            await replay(e, op.model_copy(update={"calibration": op.calibration[:8]}))
        calls.assert_not_awaited()


@host
@run
async def test_distinct_path_competition(e):
    await init(e)
    e.db.executemany(
        """INSERT INTO rag_units SELECT project,path,?,kind,line,last,symbol,refs,keywords,digest,vector FROM rag_units WHERE path='timing.py' LIMIT 1""",
        [(n,) for n in range(100, 185)],
    )
    stop = threading.Event()
    a, b = abstain.strongest(
        e.db,
        "demo",
        [memory.unpack(point(0.4, 0.1)), memory.unpack(point(0.3, 0.3))],
        stop,
    )
    assert a[0] == pytest.approx(0.12) and b[0] == 0
    assert not abstain.rescue(
        e.db, "demo", memory.unpack(point(0.4, 0.1)), [a[0]] * 9, stop
    )
    stop.set()
    with pytest.raises(ValueError, match="cancelled"):
        abstain.strongest(e.db, "demo", [], stop)

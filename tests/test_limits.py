import json
import time
from unittest.mock import patch

import pytest

from worker import limits
from worker.center import Action
from worker.engine import Engine

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def test_buckets():
    w = {"usedPercent": 97, "windowDurationMins": 10080}
    info = {
        "rateLimits": {"secondary": w},
        "rateLimitsByLimitId": {
            "codex": {
                "secondary": w,
                "primary": {"usedPercent": 0, "windowDurationMins": 300},
            },
            "private-field": {
                "primary": {
                    "usedPercent": 38,
                    "resetsAt": None,
                    "accountId": "private-data",
                }
            },
        },
    }
    result = limits.windows(info)
    assert len(result) == 3 and result[1] == {"window": "secondary", **w}
    assert "private" not in json.dumps(result)
    assert limits.windows({"rateLimits": {"primary": {"usedPercent": True}}}) == []
    assert limits.token_summary(
        {"summary": {"lifetimeTokens": 123, "unwanted": "x", "peakDailyTokens": -1}}
    ) == {"lifetimeTokens": 123}


@run
async def test_failed_refresh(e):
    with patch.object(
        limits,
        "read",
        return_value={"at": 1, "windows": [{"usedPercent": 20, "window": "secondary"}]},
    ) as read:
        await limits.refresh(e)
        with pytest.raises(ValueError):
            await limits.refresh(e)
        assert read.call_count == 1
    later = time.time() + 70
    with (
        patch.object(limits, "read", side_effect=TimeoutError),
        patch.object(time, "time", return_value=later),
    ):
        await limits.refresh(e)
    cached = limits.snapshots(Engine(e.cfg, e.cwd))["codex"]
    assert (
        cached["windows"][0]["usedPercent"] == 20
        and cached["failed"]
        and cached["at"] == 1
    )


def test_manual_snapshot(e):
    with pytest.raises(ValueError):
        Action(action="kimi_snapshot", windows=[{"period": "month", "remaining": 102}])
    w = limits.ManualWindow(period="week", remaining=42)
    previous = e.availability()
    with pytest.raises(ValueError):
        limits.manual(e, [w, w])
    limits.manual(e, [w])
    assert limits.snapshots(e)["kimi"]["source"] == "manual"
    assert limits.snapshots(e)["kimi"]["windows"][0]["remaining"] == 42
    assert e.availability() == previous
    limits.manual(e, [])
    assert not limits.snapshots(e)["kimi"]["windows"]


@run
async def test_first_failure(e):
    with patch.object(limits, "read", side_effect=TimeoutError):
        await limits.refresh(e)
    x = limits.snapshots(e)["codex"]
    assert x["failed"] and x["at"] == 0 and x["windows"] == []
    with (
        patch.object(
            limits, "read", return_value={"at": 1, "windows": [], "allowed": False}
        ),
        patch.object(time, "time", return_value=time.time() + 70),
    ):
        await limits.refresh(e)
    result = limits.snapshots(e)["codex"]
    assert result["allowed"] is False and "failed" not in result

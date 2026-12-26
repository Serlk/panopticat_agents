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


def test_tui_does_not_infer_from_context_or_account():
    from worker.quota_screen import windows

    text = "Context 71% used  Plan usage   5h limit ░░  0% used  resets in 2h 4m │ Monthly limit █░  15% used resets in 20d 3h 1m │"
    a, b = windows(text)
    assert a == {"period": "five_hours", "seconds": 7440, "remaining": 100}
    assert b["remaining"] == 85 and b["period"] == "month"
    assert not windows(text.replace("Plan usage", ""))
    assert not windows(text.replace("15%", "200%"))


@run
async def test_auto_refresh_shared_and_bounded(e):
    from worker import runtime

    e.cfg.quota_refresh_seconds = 300
    with (
        patch.object(
            runtime,
            "usage_windows",
            return_value=[{"period": "week", "seconds": 9999, "remaining": 55}],
        ) as usage,
        patch.object(
            limits,
            "read",
            return_value={"at": time.time(), "windows": [{"usedPercent": 7}]},
        ) as read,
    ):
        await limits.refresh_due(e)
        await limits.refresh_due(e)
        assert usage.call_count == read.call_count == 1
        assert e.providers.quota(e.providers.adapters["kimi"])[0] == 55
        assert e.providers.quota(e.providers.adapters["codex"])[0] is None
        assert limits.snapshots(e)["codex"]["windows"][0]["usedPercent"] == 7
        limits.put(
            e, "codex_worker", {"at": time.time(), "windows": [{"usedPercent": 101}]}
        )
        assert e.providers.quota(e.providers.adapters["codex"])[0] == 0
        with patch.object(time, "time", return_value=time.time() + 301):
            usage.side_effect = TimeoutError
            await limits.refresh_due(e)
            old = limits.snapshots(e)["kimi"]
            assert old["failed"] and old["windows"][0]["remaining"] == 55
        e.cfg.quota_refresh_seconds = 0
        await limits.refresh_due(e)
        assert usage.call_count == 2

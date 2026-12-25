"""User-initiated usage reads. Retain only public numeric metrics and window labels."""

import asyncio
import json
import os
import signal
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from .policy import Strict, require


class ManualWindow(Strict):
    period: Literal["five_hours", "week", "month"]
    remaining: int = Field(ge=0, le=100)
    resetsAt: int | None = Field(default=None, ge=1, le=253402300799)


def windows(response):
    result = []
    buckets = response.get("rateLimitsByLimitId")
    legacy = response.get("rateLimits")
    if not isinstance(legacy, dict):
        legacy = {}
    default = legacy.get("limitId") or "codex"
    groups = list(buckets.items())[:32] if isinstance(buckets, dict) else []
    groups.append((default, legacy))
    seen = set()
    for n, (name, info) in enumerate(groups, 1):
        if not isinstance(info, dict) or not isinstance(name, str):
            continue
        for key in ("primary", "secondary"):
            w = info.get(key)
            if (
                not isinstance(w, dict)
                or type(w.get("usedPercent")) is not int
                or w["usedPercent"] < 0
            ):
                continue
            if (name, key) in seen:
                continue
            seen.add((name, key))
            row = {"window": key, "usedPercent": w["usedPercent"]}
            if name != "codex":
                # Never echo arbitrary identifiers, account fields or provider-supplied prose.
                row["group"] = (
                    name
                    if name
                    in {
                        "codex-spark",
                        "code-review",
                        "codex-review",
                        "codex-other",
                        "codex-auto-review",
                    }
                    else "group-" + str(n)
                )
            for k, maximum in (
                ("resetsAt", 253402300799),
                ("windowDurationMins", 5256000),
            ):
                if type(w.get(k)) is int and 0 < w[k] <= maximum:
                    row[k] = w[k]
            result.append(row)
    return result


def token_summary(data):
    summary = data.get("summary")
    if not isinstance(summary, dict):
        return {}
    return {
        k: summary[k]
        for k in ("lifetimeTokens", "peakDailyTokens")
        if type(summary.get(k)) is int and 0 <= summary[k] < 2**53
    }


def snapshots(e):
    return {
        name: json.loads(body)
        for name, body in e.db.execute("SELECT provider,body FROM quota_snapshots")
    }


def put(e, name, snapshot):
    e.db.execute(
        "INSERT OR REPLACE INTO quota_snapshots VALUES(?,?)",
        (name, json.dumps(snapshot)),
    )


def manual(e, items):
    require(
        items is not None and len({w.period for w in items}) == len(items),
        "invalid windows",
    )
    now = time.time()
    require(
        all(w.resetsAt is None or now < w.resetsAt < now + 366 * 86400 for w in items),
        "invalid reset",
    )
    put(
        e,
        "kimi",
        {
            "at": now if items else 0,
            "windows": [w.model_dump() for w in items],
            "source": "manual",
        },
    )


async def refresh(e):
    previous = snapshots(e).get("codex", {})
    now = time.time()
    require(
        now - previous.get("attempt", 0) >= 60
        and not getattr(e, "reading_limits", False),
        "please wait",
    )
    e.reading_limits = True
    try:
        try:
            result = await read()
            require(
                bool(result.get("windows"))
                or type(result.get("allowed")) is bool
                or result.get("tokens"),
                "missing quota",
            )
        except (
            ValueError,
            OSError,
            TimeoutError,
            RuntimeError,
            asyncio.IncompleteReadError,
        ):
            result = {"at": 0, "windows": [], **previous, "failed": True}
        put(e, "codex", {**result, "attempt": now})
    finally:
        e.reading_limits = False


async def read():
    home = Path.home()
    p = await asyncio.create_subprocess_exec(
        home / ".local/bin/codex",
        "app-server",
        "--stdio",
        cwd=home / ".local/share/kimi-worker",
        env={"HOME": str(home), "PATH": "/usr/bin", "LANG": "C.UTF-8"},
        stdin=-1,
        stdout=-1,
        stderr=-3,
        limit=1048576,
        start_new_session=True,
    )

    async def send(method, params, idx=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if idx is not None:
            msg["id"] = idx
        p.stdin.write(json.dumps(msg).encode() + b"\n")
        await p.stdin.drain()
        if idx is not None:
            for _ in range(32):
                data = json.loads(await p.stdout.readline())
                require(isinstance(data, dict), "invalid reply")
                if data.get("id") == idx:
                    require(isinstance(data.get("result"), dict), "no reply")
                    return data["result"]
            raise ValueError("unexpected response")

    try:
        async with asyncio.timeout(16):
            await send(
                "initialize",
                {
                    "clientInfo": {
                        "name": "panopticat",
                        "title": "Panopticat",
                        "version": "1.0",
                    }
                },
                1,
            )
            await send("initialized", {})
            data = await send(
                "account/rateLimits/read", {"excludeResetCreditDetails": True}, 2
            )
            info = {"at": time.time(), "windows": windows(data)}
            if type(data.get("ordinaryUsageAllowed")) is bool:
                info["allowed"] = data["ordinaryUsageAllowed"]
            try:
                async with asyncio.timeout(3):
                    info["tokens"] = token_summary(
                        await send("account/usage/read", {}, 3)
                    )
            except (TimeoutError, ValueError, OSError, RuntimeError):
                pass
            return info
    finally:
        if p.returncode is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(p.wait(), 2)
            except TimeoutError:
                p.kill()
                await p.wait()

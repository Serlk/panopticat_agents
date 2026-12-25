"""One explicit local UI action, one official App Server read. Never request credits."""

import asyncio
import json
import os
import signal
import time
from pathlib import Path


def windows(response):
    result = []
    info = response.get("rateLimits") or {}
    for key in ("primary", "secondary"):
        w = info.get(key)
        if not isinstance(w, dict) or type(w.get("usedPercent")) is not int:
            continue
        row = {"window": key, "usedPercent": w["usedPercent"]}
        for k in ("resetsAt", "windowDurationMins"):
            if type(w.get(k)) is int:
                row[k] = w[k]
        result.append(row)
    return result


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
                if data.get("id") == idx:
                    return data.get("result") or {}
            raise ValueError("unexpected response")

    try:
        async with asyncio.timeout(12):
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
            return {"at": time.time(), "windows": windows(data)}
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

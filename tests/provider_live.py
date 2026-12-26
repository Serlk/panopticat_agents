"""One subscription-backed MCP plan in a disposable arithmetic repository."""

import asyncio
import tempfile
from pathlib import Path

from worker.server import build

from .test_system import fixture


async def main():
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        e.cfg.task_timeout = 120
        m = build(e)
        async with m._mcp_server.lifespan(m._mcp_server):
            info = (await m.call_tool("kimi_health", {}))[1]
            assert (
                info["profile_configured"] and info["project"]["decision"] == "allowed"
            )
            assert (await m.call_tool("kimi_availability", {}))[1]["state"] == "CLOSED"
            task = (
                await m.call_tool(
                    "kimi_plan",
                    {
                        "job": {
                            "project": "demo",
                            "mode": "SAFE",
                            "risk": "critical",
                            "task": "Inspect app.py and test_app.py in this synthetic fixture. State the arithmetic error and minimal correction in one sentence. Do not edit.",
                            "criteria": ["Identify the incorrect operator"],
                            "paths": ["app.py", "test_app.py"],
                        }
                    },
                )
            )[1]
            i = task["task_id"]
            await e.live[i]
            t = e.get(i)
            print(
                "Isolated MCP",
                i,
                t["status"],
                t.get("owner"),
                t.get("reason"),
                t.get("artifact_count", 0),
                flush=True,
            )
            assert (
                t["status"] == "COMPLETED"
                and t.get("summary")
                and t.get("artifact_count")
                and t["result_revision"] == t["base_hash"]
            )
            print("Unchanged fixture, structured result received")


asyncio.run(main())

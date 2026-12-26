"""Opt-in E2E using a temporary arithmetic fixture, a real node and offline tools."""

import asyncio
import tempfile
from pathlib import Path

from worker import board, center

from .test_system import fixture


async def main():
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        e.register(e.cwd, "demo")
        e.cfg.task_timeout = 120
        e.cfg.strata.enabled = True
        e.cfg.allowed_projects["demo"].strata_readonly = True
        s = e.providers.adapters["strata"]
        assert await s.inspect(e.cfg) == "CONFIGURED"
        center.perform(
            e,
            center.Action(
                action="card_create",
                id="demo",
                request_id="b" * 32,
                card=board.Card(
                    title="Use read_file on app.py and identify the incorrect operation in add(). Respond with a summary in JSON.",
                    criteria="State the actual arithmetic operation",
                    status="READY",
                    owner="strata",
                ),
            ),
        )
        center.perform(
            e, center.Action(action="card_dispatch", id="card-" + "b" * 32, version=1)
        )
        i = e.all()[0]["task_id"]
        await e.live[i]
        t = e.task(i)
        print(
            i,
            t["status"],
            t["reason"],
            t["owner"],
            t.get("artifact_count"),
            t["result_revision"] == t["base_hash"],
        )
        assert (
            t["status"] == "COMPLETED"
            and t["owner"] == "strata"
            and t.get("artifact_count")
            and t["base_hash"] == t["result_revision"]
        )
        assert "subtract" in t["summary"].lower() or "-" in t["summary"]


if __name__ == "__main__":
    asyncio.run(main())

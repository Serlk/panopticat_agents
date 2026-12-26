"""Run the sibling UI's Playwright checks against a disposable loopback app."""

import asyncio
import os
import subprocess
import tempfile
from pathlib import Path

import uvicorn

from worker import center
from worker.observe import record

from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.register(e.cwd, "demo")
        watch = Path(tmp) / "watch"
        watch.mkdir()
        e.register(watch, watch=True)
        record(
            e,
            e.cwd,
            {"kind": "UserPromptSubmit", "session": "fixture", "turn": "sample"},
        )
        record(
            e,
            e.cwd,
            {
                "kind": "Stop",
                "session": "fixture",
                "turn": "sample",
                "input_tokens": 1240,
                "cached_input_tokens": 200,
                "output_tokens": 37,
            },
        )
        app = center.app_for(e, ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=0, log_level="error", access_log=False
            )
        )
        runner = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            proc = await asyncio.create_subprocess_exec(
                "node",
                "check-board.mjs",
                str(port),
                cwd=ui,
                stdout=subprocess.PIPE,
                env=os.environ,
            )
            code = (await asyncio.wait_for(proc.stdout.readline(), 20)).decode().strip()
            e.pair({"code": code, "role": "control"})
            output = await asyncio.wait_for(proc.communicate(), 75)
            print(output[0].decode())
            assert proc.returncode == 0
        finally:
            server.should_exit = True
            await runner
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

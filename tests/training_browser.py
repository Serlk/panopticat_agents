"""One disposable queue, two independent Chromium processes, synthetic CPU inputs."""

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import center

from .test_lab_registry import seed
from .test_system import fixture


async def client(engine, ui, port, phase):
    proc = await asyncio.create_subprocess_exec(
        "node",
        "check-training-restart.mjs",
        str(port),
        phase,
        cwd=ui,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        # Keep the fixture's one-time pairing code in this pipe.
        line = await asyncio.wait_for(proc.stdout.readline(), 35)
        assert line, "missing browser pairing"
        engine.pair({"code": line.decode().strip(), "role": "control"})
        output, _ = await asyncio.wait_for(proc.communicate(), 80)
        assert proc.returncode == 0
        return output.decode().strip()
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()


async def main():
    assert os.environ.get("TEST_ISOLATION") == "1"
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("worker.cloud.home", return_value=Path(tmp)),
    ):
        engine = fixture(Path(tmp))
        seed(engine)
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        engine.daemon = True
        server = uvicorn.Server(
            uvicorn.Config(
                center.app_for(engine, ui / "dist"),
                host="127.0.0.1",
                port=0,
                log_level="error",
            )
        )
        runner = asyncio.create_task(server.serve())
        try:
            while not server.started and not runner.done():
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            first = await client(engine, ui, port, "lose")
            unread = engine.db.execute("SELECT run FROM lab_unread_starts").fetchall()
            assert len(unread) == 1 and unread[0][0] == first
            assert engine.db.execute("SELECT count(*) FROM lab_runs").fetchone()[0] == 1
            if first in engine.live:
                await asyncio.wait_for(engine.live[first], 40)
            recovered = await client(engine, ui, port, "recover")
            assert recovered == first
            rows = engine.db.execute("SELECT id,status FROM lab_runs").fetchall()
            assert len(rows) == 2 and all(r[1] == "COMPLETED" for r in rows)
            assert not engine.db.execute("SELECT 1 FROM lab_unread_starts").fetchone()
            print(
                "Chromium restart: recovered original receipt, no automatic POST, one explicitly confirmed rerun, two completed CPU jobs"
            )
        finally:
            server.should_exit = True
            await runner
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

"""Explicit Chromium test of recipe comparisons on a private disposable service."""

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import center, trees
from worker import lab_registry as reg

from .test_lab_recipe_pair import prepare, skill, tool
from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("worker.cloud.home", return_value=Path(tmp)),
    ):
        engine = fixture(Path(tmp))
        engine.register(engine.cwd, "demo")
        other = Path(tmp) / "other"
        other.mkdir()
        trees.git(other, "init", "-q", "-b", "main")
        engine.register(other, "other")
        await prepare(
            engine,
            skill(1, "verify-revision", "check-tests"),
            skill(2, "check-tests", "verify-revision"),
        )
        await prepare(engine, tool(1, "unique"), tool(2, "unique", "sum"))
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        engine.daemon = True
        ns = reg.scope(engine, "demo")
        before = reg.entries(engine, ns, "extension")
        server = uvicorn.Server(
            uvicorn.Config(
                center.app_for(engine, ui / "dist"),
                host="127.0.0.1",
                port=0,
                log_level="error",
            )
        )
        runner = asyncio.create_task(server.serve())
        process = None
        try:
            while not server.started and not runner.done():
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            process = await asyncio.create_subprocess_exec(
                "node",
                "check-recipes.mjs",
                str(port),
                cwd=ui,
                stdout=asyncio.subprocess.PIPE,
                env=os.environ,
            )
            code = (
                (await asyncio.wait_for(process.stdout.readline(), 40)).decode().strip()
            )
            assert code
            engine.pair({"code": code, "role": "control"})
            await asyncio.wait_for(process.communicate(), 65)
            assert process.returncode == 0
            assert reg.entries(engine, ns, "extension") == before
            assert (
                engine.db.execute(
                    "SELECT COUNT(*) FROM events WHERE event_type='LAB_EXTENSION_COMPARED'"
                ).fetchone()[0]
                == 3
            )
            print(
                "Recipe regression, numeric cases, narrow screen, pending project switch and unchanged activation counters passed."
            )
        finally:
            if process and process.returncode is None:
                process.kill()
                await process.wait()
            server.should_exit = True
            await runner
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

"""Paired Chromium against an isolated Panopticat service and synthetic Git repo."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

import uvicorn

from worker import board, center, local_order, strata_access, strata_mode, trees

from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")

    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.register(engine.cwd, "demo")
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        app_py = engine.cwd / "app.py"
        app_py.write_text(app_py.read_text() + "# centers fixture\n")
        trees.git(engine.cwd, "add", "app.py")
        trees.git(
            engine.cwd,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@localhost",
            "commit",
            "-qm",
            "centers fixture",
        )
        app_py.write_text(
            app_py.read_text()
            + '# local observation\nprofiles = {\n"cedar_turbo":{"name":"Кедр",\n"wheel_watts":130000.,"peak_nm":245.}}\n'
        )
        local = Path(tmp) / "local-grant"
        local.mkdir()
        trees.git(local, "init", "-b", "main")
        trees.git(
            local,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@localhost",
            "commit",
            "--allow-empty",
            "-m",
            "fixture",
        )
        engine.register(local, watch=True)
        engine.daemon = True
        engine.cfg.strata.enabled = True
        engine.providers.save("provider/strata", enabled=True)
        assert strata_access.enroll(engine)["granted"] == 2
        node = strata_mode.Node(engine, engine.providers.adapters["strata"])
        node.gate.path = Path(tmp) / "absent"
        node.status = strata_mode.projected(
            {
                "mode": "gaming",
                "service": "inactive",
                "profile": "compact-32.json",
                "loaded": False,
                "active": 0,
                "queued": 0,
                "manual": True,
                "game": True,
                "auto": False,
                "vram_mib": 1431.69,
                "hotspot_c": 43,
            }
        )
        node.last = time.time()

        # This isolated browser fixture must never contact the host controller.
        async def offline_poll(force=False):
            node.last = time.time()

        node.poll = offline_poll
        for title in ["Check   matching title", "Check matching title"]:
            board.edit(
                engine,
                center.Action(
                    action="card_create", id="demo", card=board.Card(title=title)
                ),
            )
        # Synthetic semantic results exercise the UI without loading any weights.
        engine.cfg.local_order = True
        engine.local_status = {"state": "IDLE"}
        _, signature = local_order.snapshot(engine, "demo")
        engine.db.execute(
            "INSERT INTO local_order VALUES(?,?,?,?)",
            (
                "demo",
                signature,
                time.time(),
                json.dumps(
                    {
                        "peak": 100000000,
                        "labels": ["tests", "tests"],
                        "pairs": [[0, 1, 92]],
                    }
                ),
            ),
        )
        app = center.app_for(engine, ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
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
                "check-centers.mjs",
                str(port),
                cwd=ui,
                stdout=asyncio.subprocess.PIPE,
                env=os.environ,
            )
            for role in ("control", "read"):
                code = (
                    (await asyncio.wait_for(process.stdout.readline(), 80))
                    .decode()
                    .strip()
                )
                assert code, "browser pairing code missing"
                engine.pair({"code": code, "role": role})
            output, _ = await asyncio.wait_for(process.communicate(), 40)
            print(output.decode())
            assert process.returncode == 0
        finally:
            if process and process.returncode is None:
                process.terminate()
                await process.wait()
            server.should_exit = True
            await runner
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

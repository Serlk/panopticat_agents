"""Browser integration using disposable sources and synthetic 256-D vectors."""

import asyncio
import math
import os
import random
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import atlas, center, local_order, memory

from .test_file_view import commit
from .test_system import fixture


def embedding(x, y):
    vector = (x, y, 0.6, *([0.0] * 253))
    length = math.hypot(*vector)
    return struct.pack("<256f", *(a / length for a in vector))


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.daemon = True
        engine.cfg.local_order = True
        engine.register(engine.cwd, "demo")
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        for group in ("queue", "events", "storage", "retry", "tests"):
            (engine.cwd / (group + ".py")).write_text(
                "".join(f"def {group}_{i}():\n    return {i}\n" for i in range(18))
            )
        (engine.cwd / "guide.md").write_text(
            "".join(f"# Event {i}\nSample text\n" for i in range(14))
        )
        (engine.cwd / "architecture.md").write_text(
            "".join(f"# Design {i}\nSample text\n" for i in range(8))
        )
        commit(engine.cwd)
        await atlas.refresh(engine, "demo")
        rng = random.Random(741)
        for idx, path in list(engine.db.execute("SELECT rowid,path FROM rag_units")):
            x, y = {
                "queue.py": (0.2, 0.6),
                "events.py": (0.7, 0.1),
                "tests.py": (-0.6, 0.04),
                "guide.md": (-0.3, -0.6),
                "architecture.md": (-0.15, -0.4),
            }.get(path, (0.1, -0.15))
            engine.db.execute(
                "UPDATE rag_units SET vector=? WHERE rowid=?",
                (embedding(rng.gauss(x, 0.18), rng.gauss(y, 0.17)), idx),
            )

        async def fake(rows):
            assert rows == [{"task": "query", "text": "повторная обработка событий"}]
            return [embedding(0.68, 0.1)]

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", fake),
        ):
            app = center.app_for(engine, ui / "dist")
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            runner = asyncio.create_task(server.serve())
            proc = None
            try:
                while not server.started and not runner.done():
                    await asyncio.sleep(0.05)
                port = server.servers[0].sockets[0].getsockname()[1]
                center.HOST = f"127.0.0.1:{port}"
                center.ORIGIN = "http://" + center.HOST
                proc = await asyncio.create_subprocess_exec(
                    "node",
                    "check-vectors.mjs",
                    str(port),
                    cwd=ui,
                    stdout=asyncio.subprocess.PIPE,
                    env=os.environ,
                )
                code = (
                    (await asyncio.wait_for(proc.stdout.readline(), 40))
                    .decode()
                    .strip()
                )
                assert code
                engine.pair({"code": code, "role": "control"})
                await asyncio.wait_for(proc.communicate(), 60)
                assert proc.returncode == 0
                print(
                    "Vector projection, source, NPU query, zoom and mobile layout passed on fixture."
                )
            finally:
                if proc and proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                server.should_exit = True
                await runner
                await engine.close()
                engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

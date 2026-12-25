import asyncio
import os
from pathlib import Path

import uvicorn

from . import discovery
from .center import app_for
from .engine import Engine
from .ipc import address, heartbeat, listen, reconcile
from .policy import load


async def main():
    os.umask(0o077)
    e = Engine(load())
    e.daemon = True
    with e.lock("orchestrator"):
        for key, p in e.cfg.allowed_projects.items():
            try:
                e.register(p.root, key)
            except (OSError, ValueError):
                pass
        await reconcile(e)
        app = app_for(e, Path.home() / ".local/share/kimi-worker/web", live=True)
        async with await listen(e, address()):
            tasks = [
                asyncio.create_task(f())
                for f in (e.monitor, lambda: heartbeat(e), lambda: discovery.monitor(e))
            ]
            try:
                web = uvicorn.Server(
                    uvicorn.Config(
                        app,
                        host="127.0.0.1",
                        port=8765,
                        access_log=False,
                        log_level="critical",
                        proxy_headers=False,
                        timeout_graceful_shutdown=3,
                    )
                )
                runner = asyncio.create_task(web.serve())
                done, _ = await asyncio.wait(
                    [runner, *tasks], return_when=asyncio.FIRST_COMPLETED
                )
                if runner not in done:
                    web.should_exit = True
                    await runner
                    raise RuntimeError("orchestrator monitor stopped")
                await runner
            finally:
                for t in tasks:
                    t.cancel()
                await e.close()
                e.db.execute("DELETE FROM heartbeat")

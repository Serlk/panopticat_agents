import asyncio
import os
import socket
from pathlib import Path

import uvicorn

from . import (
    atlas,
    browser_hello,
    codex_memory,
    discovery,
    git_center,
    knowledge_socket,
    limits,
    local_order,
    memory,
    p100_auto,
    strata,
    strata_mode,
)
from .center import app_for
from .engine import Engine
from .ipc import address, heartbeat, listen, reconcile
from .policy import load


async def main():
    os.umask(0o077)
    e = Engine(load())
    e.daemon = True
    e.live_memory_config = True
    with e.lock("orchestrator"), socket.socket() as http_socket:
        http_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        http_socket.bind(("127.0.0.1", 8765))
        http_socket.listen(128)
        http_socket.setblocking(False)
        for key, p in e.cfg.allowed_projects.items():
            try:
                e.register(p.root, key)
            except (OSError, ValueError):
                pass
        agent = e.providers.adapters["strata"]
        if e.cfg.strata.enabled and (
            os.path.lexists(strata_mode.CONTROLLER)
            or e.providers.read("strata-operation")
            or e.providers.read("strata-controller")
        ):
            strata_mode.Node(e, agent)
        from . import cloud

        for (pid,) in e.db.execute("SELECT id FROM registry").fetchall():
            cloud.bind(e, pid)
        await reconcile(e)
        app = app_for(e, Path.home() / ".local/share/kimi-worker/web", live=True)
        async with (
            await listen(e, address()),
            knowledge_socket.optional(e),
            browser_hello.optional(),
        ):
            tasks = [
                asyncio.create_task(f())
                for f in (
                    e.monitor,
                    lambda: codex_memory.monitor(e),
                    lambda: heartbeat(e),
                    lambda: discovery.monitor(e),
                    lambda: git_center.monitor(e),
                    lambda: strata.monitor(e),
                    lambda: limits.monitor(e),
                    lambda: local_order.monitor(e),
                    lambda: p100_auto.monitor(e),
                    lambda: memory.monitor(e),
                    lambda: atlas.monitor(e),
                    lambda: atlas.encode_pending(e),
                )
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
                runner = asyncio.create_task(web.serve(sockets=[http_socket]))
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
                await asyncio.gather(*tasks, return_exceptions=True)
                if agent.node:
                    await agent.node.close()
                await e.close()
                e.db.execute("DELETE FROM heartbeat")

"""Private, same-UID RPC. The HTTP application has no generic RPC endpoint."""

import asyncio
import json
import os
import re
import socket
import struct
import time
from pathlib import Path

from pydantic import BaseModel

from .engine import client_dir
from .policy import load, require
from .registry import current
from .server import build


def address():
    return Path("/run/user") / str(os.getuid()) / "panopticat.sock"


async def call(method, args):
    limit = (
        7215
        if method in ("kimi_test", "kimi_takeover")
        else (55 if method == "kimi_wait" else 45)
    )
    async with asyncio.timeout(limit):
        return await exchange(method, args)


def wire_args(value):
    # A defaulted False is different from an explicit attempt to disable SAFE.
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True)
    if isinstance(value, dict):
        return {key: wire_args(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [wire_args(item) for item in value]
    return value


async def exchange(method, args):
    reader, writer = await asyncio.open_unix_connection(
        str(address()), limit=4 * 1024**2
    )
    try:
        msg = {
            "method": method,
            "args": wire_args(args),
            "cwd": str(Path.cwd()),
        }
        writer.write(json.dumps(msg).encode() + b"\n")
        await writer.drain()
        reply = json.loads(await reader.readline())
        require(reply.get("ok"), reply.get("error", "request refused"))
        return reply["result"]
    finally:
        writer.close()


async def reconcile(e):
    for row in list(e.db.execute("SELECT unit FROM units")):
        name = row[0]
        require(
            re.fullmatch(r"kimi-worker-[a-f0-9]{32}\.service", name), "invalid unit"
        )

        async def state(name=name):
            proc = await asyncio.create_subprocess_exec(
                "/usr/bin/systemctl",
                "--user",
                "show",
                "--property=ActiveState",
                "--value",
                name,
                stdout=-1,
                stderr=-3,
            )
            return (await proc.communicate())[0].strip()

        if await state() not in (b"inactive", b"failed"):
            proc = await asyncio.create_subprocess_exec(
                "/usr/bin/systemctl", "--user", "stop", name, stdout=-3, stderr=-3
            )
            await asyncio.wait_for(proc.wait(), 10)
            require(await state() in (b"inactive", b"failed"), "worker still running")
        e.db.execute("DELETE FROM units WHERE unit=?", (name,))
    await e.recover()


async def listen(e, addr, reload=True):
    from .observe import record

    m = build(e)
    tools = {t.name: t for t in await m.list_tools()}

    async def receive(reader, writer):
        try:
            peer = writer.get_extra_info("socket").getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, 12
            )
            require(struct.unpack("3i", peer)[1] == os.getuid(), "wrong uid")
            data = json.loads(await asyncio.wait_for(reader.readline(), 5))
            cwd = Path(data["cwd"]).resolve()
            client_dir.set(cwd)
            method = data["method"]
            args = data["args"]
            if reload:
                cfg = load()
                require(cfg.state == e.root, "restart for changed root")
                e.cfg = cfg
            if method == "observe":
                record(e, cwd, args)
                result = {}
            elif method == "pair":
                result = e.pair(args)
            else:
                require(method in tools, "unknown RPC")
                if reload:
                    pid = struct.unpack("3i", peer)[0]
                    require(
                        Path(f"/proc/{pid}/cwd").resolve() == cwd,
                        "different client working directory",
                    )
                project = current(e)
                e.emit(
                    "TOOL_STARTED",
                    project=project,
                    source="codex",
                    agent="codex-mcp",
                    payload={"tool": method},
                )
                try:
                    from .runtime import job_context

                    ctx = job_context.set((e, args.get("task_id", "")))
                    try:
                        response = await m.call_tool(method, args)
                    finally:
                        job_context.reset(ctx)
                    result = response[1]
                    if "result" in result and list(
                        tools[method].outputSchema.get("properties", {})
                    ) == ["result"]:
                        result = result["result"]
                finally:
                    e.emit(
                        "TOOL_COMPLETED",
                        project=project,
                        source="codex",
                        agent="codex-mcp",
                        payload={"tool": method},
                    )
            reply = {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            from mcp.server.fastmcp.exceptions import ToolError

            error = "request refused"
            if isinstance(exc, ToolError):
                reason = str(exc).split(": ", 1)[-1]
                if re.fullmatch(r"[a-zA-Z _.,-]{1,120}", reason):
                    error = reason
            reply = {"ok": False, "error": error}
        try:
            writer.write(json.dumps(reply).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()

    addr.unlink(missing_ok=True)
    server = await asyncio.start_unix_server(receive, addr, limit=262144)
    addr.chmod(0o600)
    return server


async def heartbeat(e):
    while True:
        e.db.execute("DELETE FROM heartbeat")
        e.db.execute("INSERT INTO heartbeat VALUES(?,?)", (os.getpid(), time.time()))
        await asyncio.sleep(4)

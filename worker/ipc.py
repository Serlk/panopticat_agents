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
    if method == "strata_advice":
        limit = 125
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
            if method == "desktop_session":
                require(not args and data["cwd"] == "/", "invalid desktop request")
                result = e.desktop_session()
            elif method == "desktop_health":
                result = {
                    "version": 1,
                    "generation": e.desktop_generation()
                    if hasattr(e, "desktop_generation")
                    else None,
                    "alerts": e.db.execute(
                        "SELECT COALESCE(MAX(event_id),0) FROM events WHERE event_type IN ('TASK_COMPLETED','REVIEW_REQUESTED','QUOTA_EXCEEDED','FALLBACK_ACTIVATED','TASK_FAILED','MERGE_CONFLICT_DETECTED','PROJECT_BLOCKED','REVIEW_INVALIDATED','CONFIRMATION_REQUIRED','POLICY_WARNING','WAITING_FOR_PROVIDER')"
                    ).fetchone()[0],
                    "active": sum(
                        t["status"] in ("RUNNING", "APPLYING") for t in e.all()
                    ),
                    "queued": sum(t["status"] == "QUEUED" for t in e.all()),
                }
            elif method == "strata_advice":
                from . import strata

                pid = struct.unpack("3i", peer)[0]

                def connected():
                    return (
                        not reader.at_eof()
                        and Path(f"/proc/{pid}/cwd").resolve() == cwd
                    )

                require(connected(), "different client working directory")
                project = current(e)
                require(project, "unknown project")
                result = await strata.consult(e, project, args, connected)
            elif method == "agent":
                from . import provider_api, providers

                require(
                    Path(f"/proc/{struct.unpack('3i', peer)[0]}/cwd").resolve() == cwd,
                    "different client working directory",
                )
                project = current(e)
                if args.get("action") == "providers":
                    result = provider_api.snapshot(e, project, False)
                else:
                    require(project, "unknown project")
                    from . import cloud

                    if cloud.policy(e, project):
                        e.project(project)
                    else:
                        e.read_project(project)
                    if args.get("action") == "submit":
                        require(not e.archived(project), "archived project")
                    if args.get("action") == "list":
                        result = provider_api.snapshot(e, project)["jobs"]
                    elif args.get("action") == "checkpoint":
                        result = providers.checkpoint(e.task(args["task_id"]))
                    else:
                        require(
                            args.get("action")
                            in ("submit", "cancel", "feedback", "accept_plan", "test"),
                            "not permitted",
                        )
                        result = await provider_api.perform(
                            e,
                            provider_api.Action.model_validate(
                                args | {"project": project}
                            ),
                        )
            elif method == "observe":
                result = record(e, cwd, args) or {}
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
            if type(exc) is ValueError and str(exc) in {
                "archived project",
                "Strata project grant required",
                "Strata read-only access required",
                "wrong project context",
                "request id conflict",
                "project not registered",
                "unknown project",
                "Strata disabled",
                "replaced Strata root",
                "unknown repository",
                "missing tool",
                "unsupported Strata skills",
            }:
                error = str(exc)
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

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
from .server import build, test_peer
from .store import WriterBusy as WriterBusy  # noqa: PLC0414 - public heartbeat error
from .store import bounded_writer, immediate_writer, wait_writer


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
    if method == "p100_brief":
        limit = 185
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


async def connected_search(m, args, reader, method="memory_search"):
    """One full-duplex RPC per socket. Stop only this reader on disconnect."""
    request = asyncio.create_task(m.call_tool(method, args))
    disconnected = asyncio.create_task(reader.read(1))
    try:
        done, _ = await asyncio.wait(
            (request, disconnected), return_when=asyncio.FIRST_COMPLETED
        )
        if request not in done:
            raise ConnectionError("search disconnected")
        return await request
    finally:
        for pending in (request, disconnected):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(request, disconnected, return_exceptions=True)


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
    # A standalone STDIO client can own an active slot without owning the
    # daemon lock. Never stop its cgroups during service startup.
    with e.lock("capacity"):
        await reconcile_units(e)
        await e.recover()


async def reconcile_units(e):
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
            state = (await proc.communicate())[0].strip()
            require(proc.returncode == 0, "unit status unavailable")
            return state

        if await state() not in (b"inactive", b"failed"):
            proc = await asyncio.create_subprocess_exec(
                "/usr/bin/systemctl", "--user", "stop", name, stdout=-3, stderr=-3
            )
            await asyncio.wait_for(proc.wait(), 10)
            require(await state() in (b"inactive", b"failed"), "worker still running")
        e.db.execute("DELETE FROM units WHERE unit=?", (name,))


async def listen(e, addr, reload=True):
    from . import coordination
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

            def authorize_test():
                require(not reader.at_eof(), "client disconnected")
                if reload or method == "agent":
                    peer_pid = struct.unpack("3i", peer)[0]
                    require(
                        Path(f"/proc/{peer_pid}/cwd").resolve(strict=True) == cwd,
                        "different client working directory",
                    )
                if reload:
                    fresh = load()
                    require(fresh.state == e.root, "restart for changed root")
                    e.cfg = fresh
                checked = e.task(args["task_id"])
                require(
                    checked["project"] == project
                    and not e.archived(project)
                    and checked["result_revision"] == initial["result_revision"],
                    "test scope changed",
                )

            if method == "desktop_session":
                require(not args and data["cwd"] == "/", "invalid desktop request")
                result = e.desktop_session()
            elif method == "desktop_health":
                # One indexed snapshot for both counts. Consultations do not
                # have job rows. Count live clients, never stale recovery fences.
                jobs = e.recovery_jobs()
                result = {
                    "version": 1,
                    "generation": e.desktop_generation()
                    if hasattr(e, "desktop_generation")
                    else None,
                    "alerts": e.last_desktop_alert(),
                    "active": sum(t["status"] in ("RUNNING", "APPLYING") for t in jobs)
                    + sum(
                        bool(getattr(a, "consulting", None))
                        for a in e.providers.adapters.values()
                    )
                    + e.db.execute("SELECT count(*) FROM lab_leases").fetchone()[0],
                    "queued": sum(t["status"] == "QUEUED" for t in jobs)
                    + e.db.execute(
                        "SELECT count(*) FROM lab_runs WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES')"
                    ).fetchone()[0],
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
                if args.get("action") == "test":
                    initial = e.task(args["task_id"])
                    project = initial["project"]
                    authorize_test()
                else:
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
                            authorize=authorize_test
                            if args.get("action") == "test"
                            else None,
                        )
            elif method == "observe":
                pid = struct.unpack("3i", peer)[0]
                try:
                    verified = Path(f"/proc/{pid}/cwd").resolve(strict=True) == cwd
                except (OSError, RuntimeError):
                    verified = False
                result = record(e, cwd, args, peer_pid=pid if verified else None) or {}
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

                def started():
                    e.emit(
                        "TOOL_STARTED",
                        project=project,
                        source="codex",
                        agent="codex-mcp",
                        payload={"tool": method},
                    )

                if method == "kimi_test":
                    initial = e.task(args["task_id"])
                    project = initial["project"]
                    async with bounded_writer(e):
                        authorize_test()
                        require(e.task(args["task_id"]) == initial, "stale task")
                        e.count("mcp_calls")
                        started()
                else:
                    project = current(e)
                    started()
                try:
                    from .runtime import job_context

                    ctx = job_context.set((e, args.get("task_id", "")))
                    host = None
                    if method in (
                        "project_coordination",
                        "project_delegate",
                        "project_progress",
                    ):
                        pid = struct.unpack("3i", peer)[0]
                        if Path(f"/proc/{pid}/cwd").resolve() == cwd:
                            host = coordination.origin(pid)
                    marker = coordination.peer.set(host)
                    auth_token = test_peer.set(
                        authorize_test if method == "kimi_test" else None
                    )
                    try:
                        if method == "p100_brief":
                            from .p100 import client_check

                            def verify_client():
                                require(not reader.at_eof(), "client disconnected")
                                if reload:
                                    require(
                                        Path(f"/proc/{pid}/cwd").resolve(strict=True)
                                        == cwd
                                        and load() == e.cfg,
                                        "client or policy changed",
                                    )

                            token = client_check.set(verify_client)
                            try:
                                response = await connected_search(
                                    m, args, reader, method
                                )
                            finally:
                                client_check.reset(token)
                        elif (
                            method == "memory_search"
                            and e.cfg.mcp_embedding_policy == "share"
                        ):
                            response = await connected_search(m, args, reader)
                        else:
                            response = await m.call_tool(method, args)
                    finally:
                        test_peer.reset(auth_token)
                        coordination.peer.reset(marker)
                        job_context.reset(ctx)
                    result = response[1]
                    if "result" in result and list(
                        tools[method].outputSchema.get("properties", {})
                    ) == ["result"]:
                        result = result["result"]
                finally:
                    details = {
                        "project": project,
                        "source": "codex",
                        "agent": "codex-mcp",
                        "payload": {"tool": method},
                    }
                    if method == "kimi_test":
                        await e.notify_test("TOOL_COMPLETED", **details)
                    else:
                        e.emit("TOOL_COMPLETED", **details)
                if method == "kimi_test":
                    # The notification may have yielded after the task lock
                    # was released. Recheck access before sending test output.
                    authorize_test()
                    checked = e.task(args["task_id"])
                    require(
                        e.providers.data_allowed(checked, "codex", client=True)
                        and not e.archived(checked["project"])
                        and checked["result_revision"] == result["revision"],
                        "test scope changed",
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


def pulse(e, clock=time.monotonic):
    # A process-local tick cannot inherit liveness from a previous daemon.
    # Prove a real SQLite commit at startup and within the health deadline.
    e.assert_current()
    now = clock()
    last = e.daemon_beat[2] if e.daemon_beat else None
    if last is None or not 0 <= now - last < 12:
        pid = os.getpid()
        with immediate_writer(e):
            e.db.execute("DELETE FROM heartbeat WHERE pid<>?", (pid,))
            e.db.execute(
                "INSERT INTO heartbeat VALUES(?,?) ON CONFLICT(pid) DO UPDATE SET at=excluded.at",
                (pid, time.time()),
            )
        last = clock()
    else:
        e.db.execute("SELECT 1 FROM heartbeat LIMIT 1").fetchone()
    e.daemon_beat = time.time(), clock(), last


async def bounded_pulse(e):
    await wait_writer(e, lambda: pulse(e), clock=time.monotonic)


async def heartbeat(e):
    try:
        while True:
            await bounded_pulse(e)
            await asyncio.sleep(4)
    finally:
        e.daemon_beat = None

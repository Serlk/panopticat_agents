"""Private search-only projection for local launchers, independent of control RPC."""

import asyncio
import json
import os
import socket
import sqlite3
import stat
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import Field, StrictBool

from . import file_view, folder_index, memory, registry
from .policy import Strict, load, require


class Lookup(Strict):
    project: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,48}$")
    query: str = Field(min_length=1, max_length=240)
    working: StrictBool
    semantic: StrictBool
    auto: StrictBool = False
    generate: StrictBool = False
    auto_answer: StrictBool = False


def address():
    return Path("/run/user") / str(os.getuid()) / "panopticat-search.sock"


def aliases(e):
    # A shorthand must never shadow another project's stable ID or ambiguous name.
    rows = list(e.db.execute("SELECT id,root FROM registry"))
    used = {pid.casefold() for pid, _ in rows}
    by_name = {}
    for pid, root in rows:
        name = Path(root).name.casefold()
        if (
            name in used
            or not file_view.PROJECT_ID.fullmatch(name)
            or not memory.safe(name)
        ):
            continue
        by_name.setdefault(name, []).append(pid)
    return {
        name: ids[0]
        for name, ids in by_name.items()
        if len(ids) == 1 and folder_index.available(e, ids[0])
    }


def projects(e):
    # No absolute paths, descriptions, tasks, session IDs or provider settings.
    yield from aliases(e)
    for (pid,) in e.db.execute(
        "SELECT id FROM registry WHERE archived=0 ORDER BY id LIMIT 512"
    ):
        try:
            if folder_index.available(e, pid):
                yield pid
            elif registry.permit(e, pid):
                memory.scope(e, pid, False)
                yield pid
        except (ValueError, KeyError, OSError, RuntimeError):
            continue


async def answer(e, data):
    require(
        type(data) is dict
        and type(data.get("version")) is int
        and data["version"] == 1,
        "invalid version",
    )
    if set(data) == {"version", "list"}:
        prefix = data["list"]
        require(
            type(prefix) is str and len(prefix) <= 48 and memory.safe("a" + prefix),
            "invalid prefix",
        )
        return {
            "projects": [
                pid for pid in projects(e) if prefix.casefold() in pid.casefold()
            ][:30]
        }
    require(set(data) == {"version", "search"}, "invalid action")
    args = Lookup.model_validate(data["search"])
    pid = aliases(e).get(args.project.casefold(), args.project)
    require(
        folder_index.available(e, pid) or registry.permit(e, pid),
        "unavailable",
    )
    req = memory.Search(
        query=args.query,
        working=args.working,
        semantic=args.semantic,
        generate=args.generate,
        auto_answer=args.auto_answer,
        limit=8,
    )
    from . import query_stats

    started = time.monotonic()
    report = await memory.search(e, pid, req, launcher=True, auto=args.auto)
    query_stats.record(
        e,
        pid,
        "launcher",
        req.action,
        req.query,
        report,
        started,
        local=req.working or bool(report.get("local_source")),
    )
    # No commit subjects, nearby code, role-specific knowledge or agent output.
    hits = [
        {
            key: hit[key]
            for key in (
                "text",
                "path",
                "line",
                "end_line",
                "local_digest",
                "match",
                "power",
                "quantity",
                "suggestion",
            )
            if key in hit
        }
        for hit in report["untrusted_matches"]
        if "path" in hit
    ]
    return {
        **({"answer": report["answer"]} if "answer" in report else {}),
        "route": report["route"],
        "local_source": report["local_source"],
        "local_stale": report["local_stale"],
        "project": args.project,
        "revision": report["revision"],
        # v1 readers use NPU as the semantic route, including reused embeddings.
        "mode": "NPU" if report["mode"] == "CACHE" else report["mode"],
        "working": args.working,
        "limited": report["limited"],
        "hits": hits,
    }


@asynccontextmanager
async def optional(e):
    # This optional projection must not prevent the main daemon from starting.
    try:
        server = await listen(e, address())
    except (OSError, ValueError):
        import logging

        logging.getLogger(__name__).warning("Launcher search socket unavailable")
        yield
        return
    async with server:
        yield


async def listen(e, addr, reload=True):
    async def receive(reader, writer):
        reply = {"error": "unavailable"}
        try:
            peer = writer.get_extra_info("socket").getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, 12
            )
            require(struct.unpack("3i", peer)[1] == os.getuid(), "wrong uid")
            async with asyncio.timeout(3):
                raw = await reader.readline()
            require(raw.endswith(b"\n") and len(raw) <= 4096, "invalid request")
            if reload:
                cfg = load()
                require(cfg.state == e.root, "state changed")
                e.cfg = cfg
            data = json.loads(raw)
            generating = (
                isinstance(data, dict)
                and isinstance(data.get("search"), dict)
                and (
                    data["search"].get("generate") is True
                    or data["search"].get("auto_answer") is True
                )
            )
            async with asyncio.timeout(174 if generating else 52):
                request = asyncio.create_task(answer(e, data))
                closed = asyncio.create_task(reader.read(1))
                try:
                    await asyncio.wait(
                        [request, closed], return_when=asyncio.FIRST_COMPLETED
                    )
                    if closed.done():
                        return
                    reply = {"version": 1, "result": request.result()}
                finally:
                    request.cancel()
                    closed.cancel()
                    await asyncio.gather(request, closed, return_exceptions=True)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            RecursionError,
            sqlite3.Error,
        ):
            pass
        finally:
            try:
                writer.write(json.dumps(reply, ensure_ascii=False).encode() + b"\n")
                await writer.drain()
            except (OSError, RuntimeError):
                pass
            writer.close()

    if os.path.lexists(addr):
        info = addr.lstat()
        require(
            stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid(),
            "unexpected socket path",
        )
        addr.unlink()
    server = await asyncio.start_unix_server(
        receive, addr, limit=4096, start_serving=False
    )
    try:
        addr.chmod(0o600)
        await server.start_serving()
    except BaseException:
        server.close()
        raise
    return server

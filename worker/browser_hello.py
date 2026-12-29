"""Public compatibility check. No engine, dispatcher or project access."""

import asyncio
import fcntl
import json
import logging
import os
import socket
import stat
import struct
from contextlib import asynccontextmanager
from pathlib import Path

FRAME = 262144
MAX_CLIENTS = 8
HELLO = {
    "version": 1,
    "supported_actions": [],
    "limits": {"frame_bytes": FRAME, "results": 20},
}


def error(code):
    return {"version": 1, "ok": False, "error": code}


def strict(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)


def parse(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=strict)
    if (
        type(obj) is not dict
        or set(obj) != {"version", "op"}
        or type(obj["version"]) is not int
        or type(obj["op"]) is not str
    ):
        return error("INVALID")
    if obj["version"] != 1:
        return error("VERSION_MISMATCH")
    if obj["op"] != "capabilities.get":
        return error("UNSUPPORTED")
    return HELLO


async def read_frame(reader):
    (size,) = struct.unpack("<I", await reader.readexactly(4))
    if size > FRAME:
        return error("TOO_LARGE")
    return parse(await reader.readexactly(size))


def same_user(writer):
    peer = writer.get_extra_info("socket").getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, 12
    )
    return struct.unpack("3i", peer)[1] == os.getuid()


async def respond(reader, writer, clients):
    try:
        if not same_user(writer):
            return
        try:
            async with asyncio.timeout(0.35):
                result = await read_frame(reader)
        except TimeoutError:
            result = error("TIMEOUT")
        except (ValueError, RecursionError, asyncio.IncompleteReadError):
            result = error("INVALID")
        payload = json.dumps(result, separators=(",", ":")).encode()
        writer.write(struct.pack("<I", len(payload)) + payload)
        await asyncio.wait_for(writer.drain(), 0.05)
    except OSError:
        pass
    finally:
        clients.discard(writer)
        writer.close()


def private(folder):
    info = folder.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
        or folder.resolve() != folder
    ):
        raise PermissionError("unsafe runtime directory")


@asynccontextmanager
async def listen(runtime):
    private(runtime)
    folder = runtime / "panopticat-browser"
    folder.mkdir(mode=0o700, exist_ok=True)
    private(folder)
    path = folder / "hello.sock"
    lock = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.lexists(path):
            previous = path.lstat()
            if not (
                stat.S_ISSOCK(previous.st_mode)
                and previous.st_uid == os.getuid()
                and stat.S_IMODE(previous.st_mode) == 0o600
                and previous.st_nlink == 1
            ):
                raise FileExistsError("unexpected hello path")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.setblocking(False)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    if not os.path.samestat(previous, path.lstat()):
                        raise FileExistsError("changed hello socket") from None
                    path.unlink()
                else:
                    raise FileExistsError("socket already active")
        async with serving(path):
            yield path
    finally:
        os.close(lock)


@asynccontextmanager
async def serving(path):
    clients = set()
    tasks = set()

    def accept(reader, writer):
        if len(clients) >= MAX_CLIENTS:
            writer.close()
            return
        clients.add(writer)
        task = asyncio.create_task(respond(reader, writer, clients))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    # Bind explicitly. Passing path= to asyncio may unlink another live socket.
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(str(path))
    except BaseException:
        sock.close()
        raise
    before = path.lstat()
    try:
        path.chmod(0o600)
        sock.setblocking(False)
        server = await asyncio.start_unix_server(
            accept, sock=sock, backlog=MAX_CLIENTS, limit=FRAME
        )
        async with server:
            try:
                yield path
            finally:
                server.close()
                for writer in clients:
                    writer.close()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        sock.close()
        if path.exists() and os.path.samestat(before, path.lstat()):
            path.unlink()


@asynccontextmanager
async def optional():
    if os.environ.get("PANOPTICAT_BROWSER_HELLO") != "1":
        yield
        return
    from contextlib import AsyncExitStack

    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(
                listen(Path("/run/user") / str(os.getuid()))
            )
        except OSError:
            logging.getLogger(__name__).warning("Browser hello unavailable")
        yield

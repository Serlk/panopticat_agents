"""Private long workspaces. No model or credential access."""

import asyncio
import json
import os
import socket
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import adapters, runtime
from worker import codex_request as cr

from .test_codex_request import END, MODEL, POST, PRE, START, TURN, stream
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@run
async def test_long_private_path_enters_worker_once_and_preserves_metrics(e):
    root = e.root / ("т" * 70)
    root.mkdir(mode=0o700)
    assert len(os.fsencode(root)) >= 108
    cfg = e.cfg.model_copy(
        update={"workspace_root": str(root), "codex_request_metrics": True}
    )
    count = []

    async def execute(cmd):
        count.append(cmd)
        return {"code": 0}

    def carrier(cfg, sock, *, observer):
        assert observer and sock.parent.parent == root
        return [sock]

    async def invoke(cfg, args, *_, **kwargs):
        [sock] = args
        assert stat.S_ISSOCK(sock.lstat().st_mode)
        assert stat.S_ISSOCK((sock.parent / "m").lstat().st_mode)
        assert (sock.parent / "request.json").is_file()
        # Emulate short fixed mount destinations via a second descriptor.
        fd = os.open(sock.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            base = Path("/proc/self/fd") / str(fd)
            reader, writer = await asyncio.open_unix_connection(str(base / "w"))
            try:
                writer.write(b'{"command":"fixture"}\n')
                await writer.drain()
                assert json.loads(await reader.readline()) == {"code": 0}
            finally:
                writer.close()
                await writer.wait_closed()
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(cr.packet(PRE), str(base / "m"))
                sender.sendto(cr.packet(POST), str(base / "m"))
        finally:
            os.close(fd)
        answer = {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "done"},
        }
        return 0, stream(START, TURN, answer, END), b""

    with (
        patch.object(adapters, "codex_carrier", carrier),
        patch.object(runtime, "run", invoke),
    ):
        _, result, _ = await runtime.invoke(
            cfg, root, "fixture", None, execute, provider="codex"
        )
    assert result["_usage"]["request_evidence"] == cr.Evidence(MODEL, 1)
    assert count == ["fixture"] and not list(root.iterdir())


def test_short_address_rejects_private_directory_substitution(tmp_path):
    actual = tmp_path / ("a" * 110)
    actual.mkdir(mode=0o700)
    link = tmp_path / ("x" * 110)
    link.symlink_to(actual, target_is_directory=True)
    with pytest.raises(OSError), runtime.bind_address(link / "w"):
        pytest.fail()
    actual.chmod(0o755)
    with pytest.raises(ValueError), runtime.bind_address(actual / "m"):
        pytest.fail()
    with pytest.raises(ValueError), runtime.bind_address(actual / "arbitrary"):
        pytest.fail()
    assert not list(actual.iterdir())


@host
@run
async def test_long_mounts_inside_real_offline_sandbox(e):
    folder = e.root / ("b" * 140)
    folder.mkdir(mode=0o700)
    (folder / "private").write_text("private placeholder")
    program = """
import socket, sys
from pathlib import Path
assert not Path(sys.argv[1]).exists()
assert {x.name for x in Path('/run').iterdir()} == {'workspace.sock', 'request.sock'}
with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(3)
    s.connect('/run/workspace.sock')
    s.sendall(b'hello')
    assert s.recv(3) == b'ack'
with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as d:
    d.sendto(b'!', '/run/request.sock')
"""

    async def accept(reader, writer):
        try:
            if await reader.readexactly(5) == b"hello":
                writer.write(b"ack")
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    with cr.Observer(folder) as observer, runtime.bind_address(folder / "w") as address:
        async with await asyncio.start_unix_server(accept, address):
            args = runtime.base(e.cfg, carrier=True) + [
                "--ro-bind",
                str(folder / "w"),
                "/run/workspace.sock",
                "--ro-bind",
                str(folder / "m"),
                "/run/request.sock",
                "--remount-ro",
                "/",
                "/usr/bin/python3",
                "-I",
                "-S",
                "-B",
                "-c",
                program,
                str(folder / "private"),
            ]
            code, out, err = await runtime.run(e.cfg, args, b"", 4096, 10)
            assert code == 0 and not out, err
            observer.drain()
            assert observer.frames == [b"!"]

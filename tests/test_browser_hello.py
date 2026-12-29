import asyncio
import json
import os
import socket
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import browser_hello as hello


async def frame(path, data, size=None):
    reader, writer = await asyncio.open_unix_connection(str(path))
    try:
        writer.write(struct.pack("<I", size if size is not None else len(data)) + data)
        await writer.drain()
        (length,) = struct.unpack("<I", await reader.readexactly(4))
        assert length < 256
        result = json.loads(await reader.readexactly(length))
        assert await reader.read() == b""
        return result
    finally:
        writer.close()
        await writer.wait_closed()


def test_protocol():
    async def check(root):
        good = b'{"version":1,"op":"capabilities.get"}'
        async with hello.listen(root) as path:
            assert (
                path.stat().st_mode & 0o777 == 0o600
                and path.parent.stat().st_mode & 0o777 == 0o700
            )
            with pytest.raises(OSError):
                async with hello.listen(root):
                    pytest.fail("live socket replaced")
            assert await frame(path, good) == {
                "version": 1,
                "supported_actions": [],
                "limits": {"frame_bytes": 262144, "results": 20},
            }
            for raw in [
                b"\xff",
                b"[]",
                good.replace(b"1", b"true"),
                good.replace(b"1", b"1.0"),
                good.replace(b"{", b'{"version":1,'),
                good.replace(b"{", b'{"project":"x",'),
            ]:
                assert await frame(path, raw) == hello.error("INVALID")
            assert await frame(path, good.replace(b"1", b"2")) == hello.error(
                "VERSION_MISMATCH"
            )
            assert await frame(
                path, good.replace(b"capabilities.get", b"desktop_session")
            ) == hello.error("UNSUPPORTED")
            assert await frame(path, b"", hello.FRAME + 1) == hello.error("TOO_LARGE")
            assert await frame(path, b"", 42) == hello.error("TIMEOUT")
            with patch.object(hello, "same_user", return_value=False):
                reader, writer = await asyncio.open_unix_connection(str(path))
                assert await reader.read() == b""
                writer.close()
                await writer.wait_closed()
        assert not path.exists()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
            stale.bind(str(path))
            path.chmod(0o600)
            stale.listen()
            with pytest.raises(OSError):
                async with hello.listen(root):
                    pytest.fail("another listener replaced")
        async with hello.listen(root):
            assert await frame(path, good) == hello.HELLO
        path.write_text("keep")
        with pytest.raises(OSError):
            async with hello.listen(root):
                pytest.fail("file replaced")
        assert path.read_text() == "keep"
        path.parent.chmod(0o755)
        with pytest.raises(PermissionError):
            async with hello.listen(root):
                pytest.fail("unsafe permissions")

    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        asyncio.run(asyncio.wait_for(check(Path(folder)), 4))


def test_disabled():
    async def check():
        with (
            patch.dict(os.environ, PANOPTICAT_BROWSER_HELLO="0"),
            patch.object(hello, "listen") as hook,
        ):
            async with hello.optional():
                hook.assert_not_called()

    asyncio.run(check())

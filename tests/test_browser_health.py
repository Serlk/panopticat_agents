import hashlib
import json
import socket
import ssl
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from worker import browser_health as health

from .browser_health_pilot import context, provision

VALID = b'{"version":1,"op":"service.health","args":{}}'


@pytest.fixture
def call(tmp_path):
    pins = provision(tmp_path)
    server = context(tmp_path)

    def request(
        raw=VALID,
        *,
        client="client",
        permitted=lambda *_: True,
        ready=lambda: True,
        tls12=False,
    ):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cafile=tmp_path / "server-ca.pem")
        if tls12:
            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        if client:
            ctx.load_cert_chain(
                tmp_path / (client + ".pem"), tmp_path / (client + ".key")
            )
        a, b = socket.socketpair()
        with ThreadPoolExecutor(max_workers=1) as pool, b:
            future = pool.submit(
                health.exchange,
                a,
                server,
                pin=pins["client"],
                permitted=permitted,
                ready=ready,
            )
            try:
                b.settimeout(1)
                with ctx.wrap_socket(
                    b, server_hostname="panopticat.localhost"
                ) as stream:
                    assert stream.version() == "TLSv1.3" and not stream.session_reused
                    assert (
                        hashlib.sha256(stream.getpeercert(binary_form=True)).digest()
                        == pins["server"]
                    )
                    stream.sendall(struct.pack("<I", len(raw)) + raw)
                    end = time.monotonic() + 1
                    size = struct.unpack("<I", health.read(stream, 4, end))[0]
                    assert 0 < size <= health.FRAME
                    return json.loads(health.read(stream, size, end))
            except (OSError, EOFError):
                return None
            finally:
                future.result(timeout=2)

    return request


def test_interop_and_revoke(call):
    assert call() == {"version": 1, "ok": True, "data": {"ready": True}}
    assert call(ready=lambda: False)["data"] == {"ready": False}
    assert call(ready=lambda: None)["error"] == "BUSY"
    checks = iter([True, False])
    assert call(permitted=lambda *_: next(checks))["error"] == "FORBIDDEN"
    assert (
        call(permitted=lambda *_: False, ready=lambda: pytest.fail("revoked"))["error"]
        == "FORBIDDEN"
    )
    assert call(client=None) is None
    assert call(client="unpaired") is None
    assert call(tls12=True) is None


def test_strict_request(call):
    for raw in (
        VALID.replace(b"{}", b'{"url":"private"}'),
        VALID.replace(b"1", b"true"),
        VALID.replace(b"{", b'{"version":1,', 1),
        b"[]",
        b"\xff",
        b"x" * 4097,
    ):
        assert call(raw) == health.error("INVALID")
    assert call(VALID.replace(b"health", b"shell")) == health.error("UNSUPPORTED")
    assert call(VALID.replace(b"1", b"2")) == health.error("VERSION_MISMATCH")

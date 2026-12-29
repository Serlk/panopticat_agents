"""One P4.1 health exchange on an accepted Unix socket. No listener or grant issuer."""

import hashlib
import hmac
import json
import os
import socket
import ssl
import struct
import time

from .browser_hello import error, strict

FRAME = 4096
TIMEOUT = 0.5
OP = "service.health"


def server_context(cert, key, client_ca):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.num_tickets = 0
    ctx.options |= ssl.OP_NO_TICKET
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=client_ca)
    ctx.load_cert_chain(cert, key)
    return ctx


def peer_is_local(sock):
    if sock.family != socket.AF_UNIX:
        return False
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", raw)[1] == os.getuid()


def read(stream, size, deadline):
    buf = bytearray()
    while len(buf) < size:
        stream.settimeout(max(0, deadline - time.monotonic()))
        chunk = stream.recv(size - len(buf))
        if not chunk:
            raise EOFError
        buf.extend(chunk)
    return bytes(buf)


def parse(data):
    try:
        req = json.loads(data.decode("utf8"), object_pairs_hook=strict)
    except (ValueError, RecursionError):
        return error("INVALID")
    if (
        type(req) is not dict
        or set(req) != {"version", "op", "args"}
        or type(req["version"]) is not int
        or type(req["op"]) is not str
        or req["args"] != {}
    ):
        return error("INVALID")
    if req["version"] != 1:
        return error("VERSION_MISMATCH")
    if req["op"] != OP:
        return error("UNSUPPORTED")
    return None


def exchange(sock, ctx, *, pin, permitted, ready):
    """Use a bounded worker. Both callbacks must read already-cached state.

    Socket operations share a deadline. The caller must enforce a total
    timeout independently, since Python cannot preempt synchronous callbacks.
    """
    deadline = time.monotonic() + TIMEOUT
    try:
        with sock:
            if not peer_is_local(sock) or ctx.verify_mode != ssl.CERT_REQUIRED:
                return
            sock.settimeout(max(0, deadline - time.monotonic()))
            with ctx.wrap_socket(sock, server_side=True) as stream:
                if stream.version() != "TLSv1.3" or stream.session_reused:
                    return
                cert = stream.getpeercert(binary_form=True)
                if not cert or not hmac.compare_digest(
                    hashlib.sha256(cert).digest(), pin
                ):
                    return
                if not permitted(pin, OP):
                    response = error("FORBIDDEN")
                else:
                    size = struct.unpack("<I", read(stream, 4, deadline))[0]
                    response = (
                        parse(read(stream, size, deadline))
                        if 0 < size <= FRAME
                        else error("INVALID")
                    )
                    if response is None:
                        status = ready()
                        response = (
                            {"version": 1, "ok": True, "data": {"ready": status}}
                            if type(status) is bool
                            else error("BUSY")
                        )
                    if not permitted(pin, OP):
                        response = error("FORBIDDEN")
                if time.monotonic() >= deadline:
                    return
                encoded = json.dumps(response, separators=(",", ":")).encode()
                stream.settimeout(max(0, deadline - time.monotonic()))
                stream.sendall(struct.pack("<I", len(encoded)) + encoded)
    except (OSError, EOFError):
        # Bad peers and interrupted validation produce no diagnostic payload.
        return

"""One optional offline encoder session per daemon, bound to one authorization scope."""

import asyncio
import json
import socket
import struct
import time
import uuid
from contextlib import asynccontextmanager

from . import lab_workloads, local_order
from .policy import require
from .semantic_backends import XdnaBackend


def eligible(e, request):
    return (
        e.daemon
        and e.cfg.npu_warm_seconds > 0
        and time.monotonic() >= getattr(e, "warm_retry", 0)
        and request.priority == 0
        and request.guard is not None
        and isinstance(request.scope, tuple)
        and len(request.scope) == 6
        and request.scope[1] != "launcher"
        and local_order.enabled(e)
    )


def report(e, pid):
    return {
        "idle_limit_seconds": e.cfg.npu_warm_seconds,
        "configured_protocol": "warm-v1" if e.cfg.npu_warm_seconds else "memory-v1",
        "daemon": e.daemon,
        "cooldown": time.monotonic() < getattr(e, "warm_retry", 0),
        **getattr(e, "encoder_measurements", {}).get(pid, {}),
    }


def observe(e, pid, session, start):
    if not hasattr(e, "encoder_measurements"):
        e.encoder_measurements = {}
    stats = e.encoder_measurements.setdefault(
        pid, {"first": 0, "reused": 0, "first_ms": 0, "reused_ms": 0}
    )
    key = "first" if session.count == 1 else "reused"
    stats[key] += 1
    stats[key + "_ms"] += round((time.monotonic() - start) * 1000, 3)


def admitted(e):
    state = lab_workloads.DEVICE.get()
    return (
        state is not None
        and not e.closing
        and e.cfg.npu_warm_seconds > 0
        and local_order.enabled(e)
        and not e.options()["paused"]
        and not lab_workloads.reason(e, "NPU", continuing=state["token"])
    )


class Session:
    def __init__(self, e, reader, writer):
        self.engine = e
        self.reader = reader
        self.writer = writer
        self.nonce = uuid.uuid4().hex
        self.count = 0
        self.until = time.monotonic() + 60
        self.backend = XdnaBackend(self.exchange)

    async def frame(self, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        require(len(body) <= 65536, "frame limit")
        self.writer.write(body)
        await self.writer.drain()
        line = await self.reader.readline()
        require(line.endswith(b"\n"), "encoder disconnected")
        return json.loads(line)

    async def exchange(self, payload):
        require(
            admitted(self.engine) and self.count < 8 and time.monotonic() < self.until,
            "session ended",
        )
        lab_workloads.sent(True)
        async with asyncio.timeout(35):
            reply = await self.frame(payload)
        require(
            type(reply) is dict
            and set(reply) == {"batch", "result"}
            and type(reply["batch"]) is int
            and reply["batch"] == self.count + 1,
            "unexpected batch",
        )
        self.count += 1
        return reply["result"]

    async def stop(self):
        async with asyncio.timeout(6):
            ack = await self.frame({"op": "close-v1", "nonce": self.nonce})
        require(
            ack == {"idle": self.nonce, "batches": self.count}
            and type(ack["batches"]) is int,
            "no drain receipt",
        )
        lab_workloads.sent(False)


async def connect():
    reader, writer = await local_order.open_encoder()
    try:
        peer = writer.get_extra_info("socket").getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, 12
        )
        require(struct.unpack("3i", peer)[1] == 0, "system socket required")
        return reader, writer
    except BaseException:
        writer.close()
        raise


@asynccontextmanager
async def open_session(e):
    async with local_order.NPU:
        async with asyncio.timeout(4):
            reader, writer = await connect()
        s = Session(e, reader, writer)
        try:
            # Unknown protocol: no user inputs have been sent. Allow a cold
            # retry only on a subsequent request, never replay a sent batch.
            try:
                async with asyncio.timeout(4):
                    ready = await s.frame({"op": "warm-v1", "nonce": s.nonce})
                    require(ready == {"ready": s.nonce}, "no warm support")
            except (ValueError, OSError, TimeoutError, RecursionError):
                e.warm_retry = time.monotonic() + 300
                raise
            yield s
            await s.stop()
        finally:
            writer.close()

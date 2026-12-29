"""Owner-only hardware probe. Run in an isolated transient unit per NPU_SESSIONS.md."""

import base64
import concurrent.futures
import json
import math
import os
import resource
import socket
import statistics
import struct
import sys
import time
import uuid
from pathlib import Path


def check(ok):
    if not ok:
        raise RuntimeError("NPU session verification failed")


def probe(encoder, cgroup):
    nonce = uuid.uuid4().hex
    elapsed = []
    vectors = []
    peaks = []
    client, server = socket.socketpair()

    def handle():
        with server:
            encoder.process(server, cgroup)

    with concurrent.futures.ThreadPoolExecutor(1) as pool, client:
        job = pool.submit(handle)
        client.settimeout(45)
        with client.makefile("rb") as reader:

            def call(obj):
                client.sendall(json.dumps(obj).encode() + b"\n")
                raw = reader.readline(49153)
                if not raw:
                    job.result(timeout=2)
                check(raw.endswith(b"\n"))
                return json.loads(raw)

            check(call({"op": "warm-v1", "nonce": nonce}) == {"ready": nonce})
            before = time.monotonic()
            for index in range(6):
                query = {"task": "query", "text": f"synthetic component {index % 5}"}
                started = time.monotonic()
                reply = call({"op": "memory-v1", "inputs": [query]})
                elapsed.append(round(1000 * (time.monotonic() - started), 3))
                result = reply["result"]
                check(
                    reply["batch"] == index + 1
                    and result["revision"] == encoder.REVISION
                )
                check(
                    len(result["vectors"]) == 1 and 0 < result["peak"] <= encoder.LIMIT
                )
                peaks.append(result["peak"])
                vector = struct.unpack(
                    "<256f", base64.b64decode(result["vectors"][0], validate=True)
                )
                check(abs(math.hypot(*vector) - 1) < 1e-4)
                vectors.append(vector)
            stop = time.monotonic()
            check(
                call({"op": "close-v1", "nonce": nonce})
                == {"idle": nonce, "batches": 6}
            )
            job.result(timeout=3)
    cosine = math.sumprod(vectors[0], vectors[-1])
    check(cosine > 0.999)
    return {
        "model": encoder.REVISION,
        "first_ms": elapsed[0],
        "warm_ms": elapsed[1:],
        "warm_median_ms": statistics.median(elapsed[1:]),
        "close_ms": round(1000 * (time.monotonic() - stop), 3),
        "session_ms": round(1000 * (time.monotonic() - before), 3),
        "repeat_cosine": round(cosine, 7),
        "peak_bytes": max(peaks),
        "drained": True,
    }


def main():
    check(sys.argv[1:] == ["--local-npu"] and os.getuid() != 0 and sys.flags.isolated)
    check({n for _, n in socket.if_nameindex()} == {"lo"})
    check(Path.cwd() == Path("/tmp"))
    check(resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] >= 1024**3)
    check("NoNewPrivs:\t1" in Path("/proc/self/status").read_text())
    cgroup = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::")[-1].lstrip("/")
    check((cgroup / "cgroup.procs").read_text().split() == [str(os.getpid())])
    check(int((cgroup / "memory.swap.max").read_text()) == 0)
    check(0 < int((cgroup / "memory.max").read_text()) <= 1800000000)
    sys.path.insert(0, "/opt/probe")
    import local_encoder

    print(json.dumps(probe(local_encoder, cgroup)), flush=True)


if __name__ == "__main__":
    main()

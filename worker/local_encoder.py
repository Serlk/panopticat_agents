"""One authenticated connection per activation. Start only via the private systemd socket."""

import base64
import hashlib
import http.client
import json
import math
import os
import re
import select
import socket
import struct
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

# FastFlowLM/Embedding-Gemma-300M-NPU2, verified before each load.
REVISION = "2b760c65cc3841ff54a027e21391994efb2314bc"
ASSETS = {
    "config.json": "31825c43a0b1bc1939e34fe508211cb949771dd33aca9364e825eed360669c51",
    "model.q4nx": "dd2ecad094d1013b440820a8bc880aeb180972bc2aee1117626850620f791024",
    "tokenizer.json": "6852f8d561078cc0cebe70ca03c5bfdd0d60a45f9d2e0e1e4cc05b68e9ec329e",
    "tokenizer_config.json": "9076840490613047bc9115963ee96b7702018b0d26ba644240bf856efda93118",
}
LIMIT = 1_800_000_000
MODEL = "embed-gemma:300m"
ROOT = Path("/opt/panopticat-npu")
MAX_CARDS = 64
EXAMPLES = {
    "tests": (
        "Написать тесты и проверить результаты",
        "Создать модульные тесты",
        "Add unit tests and regression coverage",
    ),
    "docs": (
        "Обновить документацию и инструкции",
        "Написать руководство пользователя",
        "Write documentation and user guide",
    ),
    "bug": (
        "Исправить ошибку в программе",
        "Устранить сбой приложения",
        "Fix a bug or a crash",
    ),
    "speed": (
        "Ускорить работу и снизить расход памяти",
        "Оптимизация производительности",
        "Improve performance and memory usage",
    ),
    "interface": (
        "Доработать интерфейс и внешний вид приложения",
        "Переделать дизайн экрана",
        "Improve the user interface layout",
    ),
    "review": (
        "Проверить изменения и провести ревью кода",
        "Ревью реализации",
        "Review code changes",
    ),
}


def verify(directory):
    for name, digest in ASSETS.items():
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing model")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("invalid model")


def vectors(texts, proc, client, memory=False):
    if proc.poll() is not None or select.select([client], [], [], 0)[0]:
        raise ValueError("disconnected")
    # Only this service and its child share the loopback namespace.
    conn = http.client.HTTPConnection("127.0.0.1", 15642, timeout=25)
    try:
        body = {
            "model": MODEL,
            "input": texts
            if memory
            else [{"text": t, "task": "sentence_similarity"} for t in texts],
        }
        conn.request(
            "POST",
            "/v1/embeddings",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("embedding unavailable")
        rows = json.loads(response.read(512 * 1024))["data"]
    finally:
        conn.close()
    if len(rows) != len(texts):
        raise ValueError("incomplete")
    out = []
    for i, row in enumerate(rows):
        v = row["embedding"]
        if row["index"] != i or len(v) != 768:
            raise ValueError("unexpected embedding")
        norm = math.hypot(*v)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("invalid vector")
        out.append([x / norm for x in v])
    return out


def similarity(a, b):
    return math.sumprod(a, b)


def classify(titles, values):
    groups = list(EXAMPLES)
    anchors = values[len(titles) :]
    labels = []
    pairs = []
    for i, title in enumerate(titles):
        v = values[i]
        scores = sorted(
            (
                (max(similarity(v, a) for a in anchors[3 * j : 3 * j + 3]), label)
                for j, label in enumerate(groups)
            ),
            reverse=True,
        )
        best, label = scores[0]
        labels.append(label if best >= 0.58 and best - scores[1][0] >= 0.055 else None)
        for j in range(i):
            score = similarity(v, values[j])
            if score >= 0.78 and title.casefold() != titles[j].casefold():
                pairs.append([j, i, min(100, round(score * 100))])
    return {"labels": labels, "pairs": sorted(pairs, key=lambda x: -x[2])[:12]}


@contextmanager
def model(client):
    verify(ROOT / "models/models/Embedding-Gemma-300M-NPU2")
    if select.select([client], [], [], 0)[0]:
        raise ValueError("disconnected")
    proc = subprocess.Popen(
        [
            "/usr/bin/flm",
            "serve",
            "--embed",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            "15642",
            "--pmode",
            "balanced",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def infer(titles, client):
    with model(client) as proc:
        return evaluate(titles, client, proc)


def evaluate(titles, client, proc):
    memory = isinstance(titles, dict)
    texts = (
        titles["inputs"]
        if memory
        else titles + [s for group in EXAMPLES.values() for s in group]
    )
    values = []
    start = time.monotonic()
    while True:
        try:
            values.extend(vectors(texts[:8], proc, client, memory))
            break
        except ConnectionRefusedError:
            if time.monotonic() - start > 40:
                raise
            time.sleep(0.15)
    if not any(
        os.path.realpath(f) == "/dev/accel/accel0"
        for f in Path(f"/proc/{proc.pid}/fd").iterdir()
    ):
        raise ValueError("no accelerator")
    for idx in range(8, len(texts), 8):
        values.extend(vectors(texts[idx : idx + 8], proc, client, memory))
    if memory:
        packed = []
        for row in values:
            part = row[:256]
            norm = math.hypot(*part)
            if not norm or not math.isfinite(norm):
                raise ValueError("invalid vector")
            packed.append(
                base64.b64encode(
                    struct.pack("<256f", *(x / norm for x in part))
                ).decode("ascii")
            )
        return {"revision": REVISION, "vectors": packed}
    return classify(titles, values)


def receive(client, reader=None):
    peer = struct.unpack(
        "3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    if peer[1] != os.getuid():
        raise ValueError("wrong user")
    client.settimeout(4)
    if reader is not None:
        return frame(reader)
    with client.makefile("rb") as stream:
        return frame(stream)


def frame(reader):
    line = reader.readline(65537)
    if len(line) > 65536 or not line.endswith(b"\n"):
        raise ValueError("input limit")
    titles = json.loads(line)
    if isinstance(titles, dict):
        if (
            set(titles) == {"op", "nonce"}
            and titles["op"] in ("barrier-v1", "warm-v1", "close-v1")
            and isinstance(titles["nonce"], str)
            and re.fullmatch(r"[a-f0-9]{32}", titles["nonce"])
        ):
            return titles
        rows = titles.get("inputs")
        if not (
            set(titles) == {"op", "inputs"}
            and titles["op"] == "memory-v1"
            and isinstance(rows, list)
            and 1 <= len(rows) <= 32
            and all(
                isinstance(row, dict)
                and set(row) == {"text", "task"}
                and row["task"] in ("query", "document", "code_retrieval")
                and isinstance(row["text"], str)
                and 1 <= len(row["text"]) <= 320
                and row["text"].isprintable()
                for row in rows
            )
        ):
            raise ValueError("invalid memory request")
        return titles
    if not (
        isinstance(titles, list)
        and 1 <= len(titles) <= MAX_CARDS
        and all(
            isinstance(t, str) and 3 <= len(t) <= 240 and t.isprintable()
            for t in titles
        )
    ):
        raise ValueError("invalid input")
    return titles


def send(client, result):
    client.sendall(json.dumps(result, allow_nan=False).encode() + b"\n")


def session(client, cgroup, reader, nonce):
    """Stop-and-wait frames. Only the final idle receipt releases the device."""
    client.settimeout(16)
    send(client, {"ready": nonce})
    deadline = time.monotonic() + 80
    with ExitStack() as stack:
        proc = None
        count = 0
        while True:
            request = frame(reader)
            if request == {"op": "close-v1", "nonce": nonce}:
                break
            if (
                not isinstance(request, dict)
                or request["op"] != "memory-v1"
                or count >= 8
                or time.monotonic() >= deadline
            ):
                raise ValueError("invalid warm request")
            if proc is None:
                proc = stack.enter_context(model(client))
            result = evaluate(request, client, proc)
            count += 1
            result["peak"] = int((cgroup / "memory.peak").read_text())
            send(client, {"batch": count, "result": result})
    # The cgroup is private to this activation. Fail closed if there is
    # a remaining runtime child or the process list cannot be verified.
    if (cgroup / "cgroup.procs").read_text().split() != [str(os.getpid())]:
        raise ValueError("encoder not drained")
    send(client, {"idle": nonce, "batches": count})


def process(client, cgroup):
    with client.makefile("rb") as reader:
        titles = receive(client, reader)
        if isinstance(titles, dict):
            if titles["op"] == "warm-v1":
                session(client, cgroup, reader, titles["nonce"])
                return
            if titles["op"] == "close-v1":
                raise ValueError("unexpected close")

    if isinstance(titles, dict) and titles["op"] == "barrier-v1":
        # Socket activation uses one connection, Accept=no. By this accept the
        # previous unit has exited and its process group has been collected.
        result = {"idle": titles["nonce"]}
    else:
        result = infer(titles, client)
        result["peak"] = int((cgroup / "memory.peak").read_text())
    send(client, result)


def main():
    if (
        os.getuid() == 0
        or os.getenv("LISTEN_PID") != str(os.getpid())
        or os.getenv("LISTEN_FDS") != "1"
    ):
        raise RuntimeError("socket activation required")
    cgroup = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::")[-1].lstrip("/")
    if (
        not 0 < int((cgroup / "memory.max").read_text()) <= LIMIT
        or int((cgroup / "memory.swap.max").read_text()) != 0
    ):
        raise RuntimeError("memory isolation unavailable")
    with socket.socket(fileno=3) as listener:
        listener.settimeout(5)
        with listener.accept()[0] as client:
            try:
                process(client, cgroup)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                http.client.HTTPException,
                RecursionError,
                OverflowError,
            ):
                # Private request contents and model errors stay out of the system journal.
                return


if __name__ == "__main__":
    main()

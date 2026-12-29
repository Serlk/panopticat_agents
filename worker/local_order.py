"""Low-priority, offline suggestions for the existing Order view. No job authority."""

import asyncio
import fcntl
import hashlib
import json
import math
import os
import socket
import stat
import struct
import time
from pathlib import Path

from . import lab_workloads, order_fallback, profiles
from .local_encoder import EXAMPLES, LIMIT, MAX_CARDS, REVISION
from .policy import SENSITIVE_PATTERN, require

SOCKET = Path(f"/run/panopticat-npu-{os.getuid()}.sock")
VERSION = REVISION + "-1"
INTERVAL = 60


def present():
    try:
        st = SOCKET.lstat()
        return (
            stat.S_ISSOCK(st.st_mode)
            and st.st_uid == os.getuid()
            and stat.S_IMODE(st.st_mode) == 0o600
        )
    except OSError:
        return False


def validate(result, n, *, codex=False):
    require(
        type(result) is dict
        and set(result)
        == ({"labels", "pairs"} if codex else {"labels", "pairs", "peak"}),
        "invalid report",
    )
    labels, pairs = result["labels"], result["pairs"]
    if not codex:
        peak = result["peak"]
        require(type(peak) is int and 0 < peak <= LIMIT, "memory budget")
    require(
        type(labels) is list
        and len(labels) == n
        and all(x is None or (type(x) is str and x in EXAMPLES) for x in labels),
        "invalid categories",
    )
    require(type(pairs) is list and len(pairs) <= 12, "invalid pair count")
    seen = set()
    for pair in pairs:
        require(
            type(pair) is list
            and len(pair) == 3
            and all(type(i) is int for i in pair)
            and 0 <= pair[0] < pair[1] < n
            and 78 <= pair[2] <= 100
            and tuple(pair[:2]) not in seen,
            "invalid match",
        )
        seen.add(tuple(pair[:2]))
    return result


NPU = asyncio.Lock()


async def encode(titles):
    require(type(titles) is list and 1 <= len(titles) <= MAX_CARDS, "invalid titles")
    return validate(await exchange(titles), len(titles))


# One service activation per connection, including barriers and failed
# handshakes. All workspaces of this UID share the same system socket.
ACTIVATIONS = Path("/run/user") / str(os.getuid()) / "panopticat-npu.starts"
WINDOW_NS = 11_000_000_000
HISTORY = struct.Struct("<4Q")


def reserve_activation():
    """Never wait with a device lease. Persist only monotonic timestamps."""
    parent = os.open(ACTIVATIONS.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(parent)
        require(
            info.st_uid == os.getuid() and not info.st_mode & 0o077,
            "unsafe runtime directory",
        )
        fd = os.open(
            ACTIVATIONS.name,
            os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CREAT,
            0o600,
            dir_fd=parent,
        )
    finally:
        os.close(parent)
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and not info.st_mode & 0o077,
            "unsafe activation history",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise lab_workloads.Busy() from None
        raw = os.pread(fd, HISTORY.size + 1, 0)
        require(len(raw) in (0, HISTORY.size), "invalid activation history")
        starts = HISTORY.unpack(raw) if raw else (0, 0, 0, 0)
        now = time.monotonic_ns()
        require(
            starts[-1] <= now and list(starts) == sorted(starts),
            "invalid activation time",
        )
        if starts[0] and now - starts[0] < WINDOW_NS:
            raise lab_workloads.Busy()
        require(
            os.pwrite(fd, HISTORY.pack(*starts[1:], now), 0) == HISTORY.size,
            "incomplete activation history",
        )
    finally:
        os.close(fd)


async def open_encoder():
    require(present(), "missing private socket")
    reserve_activation()
    return await asyncio.open_unix_connection(SOCKET, limit=49152)


async def exchange(titles):
    body = json.dumps(titles, ensure_ascii=False).encode() + b"\n"
    require(
        present() and len(body) <= 65536,
        "invalid NPU request",
    )
    async with NPU, asyncio.timeout(135):
        reader, writer = await open_encoder()
        try:
            sock = writer.get_extra_info("socket")
            peer = struct.unpack(
                "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            require(peer[1] == 0, "system socket required")
            # A queued shadow request can be revoked while connect() waits.
            guard = (lab_workloads.DEVICE.get() or {}).get("before_send")
            if guard:
                guard()
            lab_workloads.sent(True)
            writer.write(body)
            await writer.drain()
            line = await reader.readline()
            require(line.endswith(b"\n"), "NPU unavailable")
            result = json.loads(line)
            lab_workloads.sent(False)
            return result
        finally:
            writer.close()
            await writer.wait_closed()


def snapshot(e, pid):
    row = e.db.execute("SELECT archived FROM registry WHERE id=?", (pid,)).fetchone()
    if (
        not row
        or row[0]
        or profiles.stored(e, pid)[1].lifecycle_stage in ("PAUSED", "ARCHIVED")
    ):
        return [], ""
    rows = e.db.execute(
        """SELECT id,json_extract(body,'$.title') FROM cards
        WHERE project=? AND job_id IS NULL AND json_extract(body,'$.source') IN ('manual','progress')
        AND json_extract(body,'$.status') NOT IN ('COMPLETED','CANCELLED')
        ORDER BY json_extract(body,'$.updated') DESC,id LIMIT ?""",
        (pid, MAX_CARDS),
    )
    items = []
    for key, title in rows:
        if isinstance(title, str) and not SENSITIVE_PATTERN.search(title.encode()):
            text = " ".join(title.split())
            if 3 <= len(text) <= 240 and text.isprintable():
                items.append((key, text))
    # Changes to status or activity alone should never cost another request.
    items.sort()
    signature = hashlib.sha256(json.dumps([VERSION, pid, items]).encode()).hexdigest()
    return items, signature


def cached(e, pid, signature):
    return e.db.execute(
        "SELECT at,result FROM local_order WHERE project=? AND signature=?",
        (pid, signature),
    ).fetchone()


def enabled(e):
    return e.cfg.local_order and not e.cfg.local_gguf


def status(e, pid=None):
    """Describe the scheduler without opening the socket or waking the model."""
    if not enabled(e):
        return {"limit": LIMIT, "state": "OFF"}
    info = {"limit": LIMIT, "state": "STARTING", **getattr(e, "local_status", {})}
    if info["state"] == "PAUSED":
        return info
    if not present():
        return {**info, "state": "UNAVAILABLE", "reason": "socket"}
    if info.get("reason") == "monitor":
        return info
    now = time.monotonic()
    retry = getattr(e, "local_retry", {})
    if pid is not None:
        delay = retry.get(pid, 0) - now
        if delay > 0:
            return {
                **info,
                "state": "UNAVAILABLE",
                "reason": "retry",
                "retry_seconds": math.ceil(delay),
            }
        if info["state"] == "RUNNING" and getattr(e, "local_cursor", None) != pid:
            info["state"] = "IDLE"
    elif any(deadline > now for deadline in retry.values()):
        info["partial"] = True
    return info


def report(e, pid):
    info = status(e, pid)
    if not enabled(e):
        return info
    items, signature = snapshot(e, pid)
    info.update(count=len(items))
    row = cached(e, pid, signature) if items else None
    fallback = order_fallback.lookup(e, pid, signature) if items and not row else None
    if fallback:
        info.update(
            fallback={"task": fallback["task_id"], "status": fallback["status"]}
        )
    if row or (fallback and fallback["status"] == "COMPLETED"):
        try:
            if row:
                result = validate(json.loads(row["result"]), len(items))
                info.update(at=row["at"], peak=result["peak"], source="npu")
            else:
                result = validate(fallback.get("order_result"), len(items), codex=True)
                info.update(at=fallback["updated"], source="codex")
        except (ValueError, TypeError, RecursionError):
            return {**info, "invalid_result": True}
        info.update(
            groups=[
                {"card": items[i][0], "label": label}
                for i, label in enumerate(result["labels"])
                if label
            ],
            matches=[
                {"card": items[a][0], "related": items[b][0], "score": v}
                for a, b, v in result["pairs"]
            ],
        )
    return info


def publish(e):
    """Retry a completed local comparison without replaying the encoder."""
    pending = getattr(e, "order_pending", None)
    if not pending:
        return True
    pid, signature, result, at = pending
    e.order_pending = None
    e.assert_current()
    try:
        with lab_workloads.immediate(e):
            if not enabled(e) or e.options()["paused"]:
                return True
            items, current = snapshot(e, pid)
            if current != signature or cached(e, pid, signature):
                return True
            e.db.execute(
                "INSERT OR REPLACE INTO local_order VALUES(?,?,?,?)",
                (pid, signature, at, json.dumps(result)),
            )
            e.emit(
                "LOCAL_ORDER_READY",
                source="local",
                agent="gemma-npu",
                project=pid,
                payload={
                    "items": len(items),
                    "pairs": len(result["pairs"]),
                    "peak": result["peak"],
                },
            )
    except lab_workloads.Busy:
        e.order_pending = pending
        e.local_status = {"state": "BUSY"}
        return False
    return True


async def cycle(e):
    if not enabled(e):
        e.order_pending = None
        return
    if not publish(e):
        return
    reason = lab_workloads.reason(e, "NPU")
    if e.options()["paused"] or reason:
        e.local_status = {
            "state": "BUSY" if reason in ("busy", "training") else "PAUSED"
        }
        return
    projects = e.db.execute("""SELECT DISTINCT project FROM cards WHERE job_id IS NULL
        AND json_extract(body,'$.source') IN ('manual','progress') ORDER BY project""").fetchall()
    online = present()
    for (record,) in e.db.execute("""SELECT body FROM jobs WHERE
            length(json_extract(body,'$.order_digest'))=64 AND json_extract(body,'$.rag_sample') IS NULL AND
            json_extract(body,'$.status') IN ('QUEUED','WAITING_FOR_PROVIDER')""").fetchall():
        pending = json.loads(record)
        pid = pending["project"]
        if (
            not order_fallback.allowed(e, pid)
            or snapshot(e, pid)[1] != pending["order_digest"]
        ):
            e.cancel(pending["task_id"])
    cursor = getattr(e, "local_cursor", "")
    retry = getattr(e, "local_retry", {})
    e.local_retry = retry
    for (pid,) in sorted(projects, key=lambda row: (row[0] <= cursor, row[0])):
        try:
            items, signature = snapshot(e, pid)
        except (ValueError, KeyError, OSError, RuntimeError):
            continue
        if not items:
            if e.db.execute(
                "SELECT 1 FROM local_order WHERE project=?", (pid,)
            ).fetchone():
                try:
                    with lab_workloads.immediate(e):
                        if not snapshot(e, pid)[0]:
                            e.db.execute(
                                "DELETE FROM local_order WHERE project=?", (pid,)
                            )
                except lab_workloads.Busy:
                    e.local_status = {"state": "BUSY"}
                    return
            continue
        if cached(e, pid, signature):
            continue
        old = order_fallback.lookup(e, pid, signature)
        if old and old["status"] in ("RUNNING", "QUEUED", "WAITING_FOR_PROVIDER"):
            if (
                not online
                or retry.get(pid, 0) > time.monotonic()
                or old["status"] == "RUNNING"
            ):
                continue
            # Recovered before dispatch. Never race a live Codex run.
            if e.cancel(old["task_id"])["status"] != "CANCELLED":
                continue
        e.local_cursor = pid
        if not online or retry.get(pid, 0) > time.monotonic():
            if not old:
                order_fallback.enqueue(e, pid, items, signature)
            continue
        if NPU.locked() or getattr(e, "semantic_queue", ()):
            continue
        e.local_status = {"state": "RUNNING"}
        try:
            result = await lab_workloads.accelerated(
                e, encode, [title for _, title in items]
            )
        except lab_workloads.Busy:
            e.local_status = {"state": "BUSY"}
            return
        except (ValueError, OSError, TimeoutError, RecursionError):
            retry[pid] = time.monotonic() + 900
            e.local_status = {"state": "IDLE"}
            order_fallback.enqueue(e, pid, items, signature)
            return
        retry.pop(pid, None)
        # Save only the bounded projection, not titles or a model prompt.
        e.order_pending = (pid, signature, result, time.time())
        if not publish(e):
            return
        break
    last = e.db.execute(
        "SELECT at,json_extract(result,'$.peak') FROM local_order ORDER BY at DESC LIMIT 1"
    ).fetchone()
    e.local_status = {
        "state": "IDLE",
        **({"latest": last[0], "last_peak": last[1]} if last else {}),
    }


def battery():
    try:
        return any(
            x.read_text().strip() == "Discharging"
            for x in Path("/sys/class/power_supply").glob("BAT*/status")
        )
    except OSError:
        return True


async def monitor(e):
    if enabled(e):
        e.local_status = {"state": "STARTING"}
    await asyncio.sleep(10)
    while True:
        try:
            await cycle(e)
            delay = (
                4
                if getattr(e, "order_pending", None)
                else INTERVAL * (5 if battery() else 1)
            )
        except Exception:  # noqa: BLE001 - optional monitor must stay isolated
            # An unexpected error must never terminate the scheduler or trigger a cloud retry.
            e.local_status = {"state": "UNAVAILABLE", "reason": "monitor"}
            delay = 900
        await asyncio.sleep(delay)

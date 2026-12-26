"""Low-priority, offline suggestions for the existing Order view. No job authority."""

import asyncio
import hashlib
import json
import os
import socket
import stat
import struct
import time
from pathlib import Path

from . import order_fallback, profiles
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


async def exchange(titles):
    body = json.dumps(titles, ensure_ascii=False).encode() + b"\n"
    require(
        present() and len(body) <= 65536,
        "invalid NPU request",
    )
    async with NPU, asyncio.timeout(135):
        reader, writer = await asyncio.open_unix_connection(SOCKET, limit=49152)
        try:
            sock = writer.get_extra_info("socket")
            peer = struct.unpack(
                "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            require(peer[1] == 0, "system socket required")
            writer.write(body)
            await writer.drain()
            line = await reader.readline()
            require(line.endswith(b"\n"), "NPU unavailable")
            return json.loads(line)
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


def status(e):
    return {
        "limit": LIMIT,
        "state": "OFF",
        **(getattr(e, "local_status", {}) if enabled(e) else {}),
    }


def report(e, pid):
    info = status(e)
    if not enabled(e):
        return info
    items, signature = snapshot(e, pid)
    info.update(count=len(items))
    if info["state"] != "PAUSED":
        if (
            not present()
            or getattr(e, "local_retry", {}).get(pid, 0) > time.monotonic()
        ):
            info["state"] = "UNAVAILABLE"
        elif info["state"] == "RUNNING" and getattr(e, "local_cursor", None) != pid:
            info["state"] = "IDLE"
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
            return {**info, "state": "UNAVAILABLE"}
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


async def cycle(e):
    if not enabled(e):
        return
    if e.options()["paused"]:
        e.local_status = {"state": "PAUSED"}
        return
    projects = e.db.execute("""SELECT DISTINCT project FROM cards WHERE job_id IS NULL
        AND json_extract(body,'$.source') IN ('manual','progress') ORDER BY project""").fetchall()
    online = present()
    for (record,) in e.db.execute("""SELECT body FROM jobs WHERE
            json_extract(body,'$.order_digest') IS NOT NULL AND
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
            e.db.execute("DELETE FROM local_order WHERE project=?", (pid,))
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
        if NPU.locked():
            continue
        e.local_status = {"state": "RUNNING"}
        try:
            result = await encode([title for _, title in items])
        except (ValueError, OSError, TimeoutError, RecursionError):
            retry[pid] = time.monotonic() + 900
            e.local_status = {"state": "UNAVAILABLE"}
            order_fallback.enqueue(e, pid, items, signature)
            return
        retry.pop(pid, None)
        if (
            enabled(e)
            and not e.options()["paused"]
            and snapshot(e, pid)[1] == signature
        ):
            with e.transaction():
                e.db.execute(
                    "INSERT OR REPLACE INTO local_order VALUES(?,?,?,?)",
                    (pid, signature, time.time(), json.dumps(result)),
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
        break
    last = e.db.execute(
        "SELECT at,json_extract(result,'$.peak') FROM local_order ORDER BY at DESC LIMIT 1"
    ).fetchone()
    e.local_status = {
        "state": "UNAVAILABLE"
        if not online or any(v > time.monotonic() for v in retry.values())
        else "IDLE",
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
            delay = INTERVAL * (5 if battery() else 1)
        except Exception:  # noqa: BLE001 - optional monitor must stay isolated
            # An unexpected error must never terminate the scheduler or trigger a cloud retry.
            e.local_status = {"state": "UNAVAILABLE"}
            delay = 900
        await asyncio.sleep(delay)

"""Bounded in-process cache. Payloads never contain documents or agent instructions."""

import math
import sqlite3
import time
from collections import deque
from contextlib import suppress

from . import folder_index
from .embedding_profiles import SPACE, digest
from .policy import require

MAX_ENTRIES = 384
TTL = 120
# Two sequential shadow passes share a 40 s lifetime. Leave time for
# preflight and validation. Never start a late cold packet just to cancel it.
SHADOW_TIMEOUT = 19
COLD_MARGIN = 8


def check_window(started):
    if time.monotonic() - started > SHADOW_TIMEOUT - COLD_MARGIN:
        raise TimeoutError("insufficient shadow dispatch window")


def prune(cache):
    for k in list(cache):
        if cache[k][0] <= time.monotonic():
            del cache[k]


def put(cache, key, value, bound=MAX_ENTRIES):
    cache.pop(key, None)
    while len(cache) >= bound:
        cache.pop(next(iter(cache)))
    cache[key] = (time.monotonic() + TTL, value)


def get(cache, key):
    if key in cache:
        expiry, data = cache.pop(key)
        if expiry > time.monotonic():
            cache[key] = (expiry, data)
            return data
    return None


def measure(e, pid, profile, counts, ms, error):
    e.db.execute(
        """INSERT INTO semantic_totals(project,profile,calls,hits,computed,collapsed,ms,failed)
        VALUES(?,?,1,?,?,?,?,?) ON CONFLICT(project,profile) DO UPDATE SET
        calls=calls+1,hits=hits+excluded.hits,computed=computed+excluded.computed,
        collapsed=collapsed+excluded.collapsed,ms=ms+excluded.ms,failed=failed+excluded.failed""",
        (pid, profile, *counts, ms, error),
    )
    event = (
        "EMBEDDING_BACKEND_FAILED"
        if error
        else "EMBEDDING_BATCH_COMPLETED"
        if counts[1]
        else "SEMANTIC_CACHE_HIT"
        if counts[0]
        else "EMBEDDING_BATCH_SHARED"
    )
    e.emit(
        event,
        project=pid.removeprefix(folder_index.PREFIX),
        source="semantic",
        payload={
            "profile": profile,
            "hits": counts[0],
            "computed": counts[1],
            "ms": ms,
        },
        key=f"semantic:{pid}:{event}:{int(time.time() // 60)}",
    )


def vector_namespace(pid, scope, rev, pin, profile):
    from . import memory

    return (
        pid,
        scope,
        rev,
        memory.sha(repr(pin)),
        SPACE,
        profile.summary()["fingerprint"],
    )


def observe(e, namespace, tally, failed):
    # A bounded, volatile window. Store only numbers and the partition key.
    pid, scope, revision, pin, space, _ = namespace
    key = (pid, revision, pin, space)
    if not hasattr(e, "semantic_windows"):
        e.semantic_windows = {}
    windows = e.semantic_windows
    window = windows.pop(key, deque(maxlen=128))
    if len(windows) >= 32:
        windows.pop(next(iter(windows)))
    windows[key] = window
    window.append(
        (
            scope.startswith("shadow:"),
            tuple(tally["waits"]),
            int(tally.get("refused", False)),
            tally.get("confirmed", 0) if failed else 0,
        )
    )


def report(e, pid, pin, rev):
    from . import memory

    key = (pid, rev, memory.sha(repr(pin)), SPACE)
    window = getattr(e, "semantic_windows", {}).get(key, ())
    result = {
        "requests": len(window),
        "limit": 128,
        "refused": sum(r[2] for r in window),
        "discarded": sum(r[3] for r in window),
    }
    for shadow, name in ((False, "interactive"), (True, "shadow")):
        waits = sorted(
            ms
            for background, samples, _, _ in window
            if background == shadow
            for ms in samples
        )
        result[name] = {
            "segments": len(waits),
            "p50_ms": waits[math.ceil(0.5 * len(waits)) - 1] if waits else None,
            "p95_ms": waits[math.ceil(0.95 * len(waits)) - 1] if waits else None,
        }
    return result


def peek(e, namespace, task, text):
    """Reuse only existing vectors. A miss cannot enqueue work or refresh TTL."""
    from . import memory

    key = (*namespace, digest({"task": task, "text": text}))
    blob = get(getattr(e, "query_vectors", {}), key)
    return memory.unpack(blob) if blob is not None else None


async def vectors(
    e, pid, pin, rev, query, documents, *, scope, profile, verify=None, symmetric=False
):
    from . import memory

    # Task titles are peers. Bind the input role to the cache key and keep
    # asymmetric query/document retrieval for ordinary searches.
    require(
        not symmetric or scope.startswith("shadow:tasks-v2:"), "unsupported comparison"
    )
    rows = [{"task": "document" if symmetric else "query", "text": query}, *documents]
    require(
        1 <= len(rows) <= 32
        and all(
            set(r) == {"text", "task"}
            and r["task"] in {"query", "document", "code_retrieval"}
            and 1 <= len(r["text"]) <= 320
            and memory.safe(r["text"])
            for r in rows
        ),
        "invalid batch",
    )
    cache = getattr(e, "query_vectors", {})
    e.query_vectors = cache
    prune(cache)
    started = time.monotonic()
    namespace = vector_namespace(pid, scope, rev, pin, profile)
    keys = [(*namespace, digest(row)) for row in rows]
    missing = {}
    values = {}
    hits = 0
    for key, row in zip(keys, rows, strict=True):
        v = get(cache, key)
        if v is not None:
            memory.unpack(v)
            values[key] = v
            hits += 1
        else:
            missing[key] = row

    shadow = scope.startswith("shadow:")

    def before_send():
        if verify:
            verify()
        check_window(started)

    async def guard():
        await memory.pre_dispatch(
            e, pid, pin, rev, scope == "mcp" or scope.startswith("client:")
        )

        if shadow:
            before_send()
        elif verify:
            verify()

    tally = {"shared": 0, "waits": [], "ready": time.monotonic()}
    token = None
    if scope == "panel" and pid in getattr(e, "cache_trials", {}):
        from . import cache_trial

        with suppress(sqlite3.Error, ValueError, RuntimeError, OSError):
            token = cache_trial.begin(e, namespace, keys, hits)
    error = 1
    try:
        if missing:
            blobs = await memory.leased_embed(
                e,
                list(missing.values()),
                scope=namespace,
                priority=2 if shadow else 0,
                guard=guard,
                tally=tally,
                before_send=before_send if shadow else None,
                # atlas.interactive() already holds off indexing for 25 s.
                # Avoid an extra cold load when there is no foreground traffic.
                sliceable=shadow and time.monotonic() < getattr(e, "rag_idle_after", 0),
            )
            if pid.startswith(folder_index.PREFIX):
                # The folder or its grant can change while the device is busy.
                await guard()
            elif verify:
                verify()
            require(len(blobs) == len(missing), "incomplete batch")
            for blob in blobs:
                memory.unpack(blob)
            for key, blob in zip(missing, blobs, strict=True):
                values[key] = blob
                # Clipling direct lookups keep only the query, never ephemeral sources.
                if scope != "launcher" or key == keys[0]:
                    put(cache, key, blob)
        error = 0
        return [values[k] for k in keys], not missing
    finally:
        # Monitoring must not turn a successful search into a failure.
        if token is not None:
            with suppress(sqlite3.Error, ValueError, RuntimeError, OSError):
                cache_trial.settle(e, token, error)
        if missing:
            observe(e, namespace, tally, error)
        with suppress(sqlite3.Error):
            measure(
                e,
                pid,
                profile.id,
                (
                    hits,
                    0 if error else len(missing) - tally["shared"],
                    len(rows) - hits - len(missing) + (0 if error else tally["shared"]),
                ),
                round(1000 * (time.monotonic() - started)),
                error,
            )

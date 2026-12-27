"""Incremental, project-bound navigation metadata for the existing memory service."""

import asyncio
import hashlib
import json
import re
import sqlite3
import subprocess
import time
from pathlib import PurePosixPath

from . import file_view, git_safe, local_order, memory, registry, structure
from .policy import require

PAGE = 64
MAX_FILE = 512 * 1024
PAGE_BYTES = 2 * 1024**2
VERSION = "structure-v1:" + memory.VERSION
ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    sqlite3.Error,
    subprocess.SubprocessError,
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_projects(
 project TEXT PRIMARY KEY, pin TEXT NOT NULL, revision TEXT NOT NULL,
 checked REAL NOT NULL, total INTEGER NOT NULL, skipped INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rag_files(
 project TEXT NOT NULL,path TEXT NOT NULL,oid TEXT NOT NULL,size INTEGER NOT NULL,
 state TEXT NOT NULL,PRIMARY KEY(project,path));
CREATE INDEX IF NOT EXISTS rag_queue ON rag_files(project,state,path);
CREATE TABLE IF NOT EXISTS rag_units(
 project TEXT NOT NULL,path TEXT NOT NULL,seq INTEGER NOT NULL,kind TEXT NOT NULL,
 line INTEGER NOT NULL,last INTEGER NOT NULL,symbol TEXT NOT NULL,refs TEXT NOT NULL,
 keywords TEXT NOT NULL,digest TEXT NOT NULL,vector BLOB,PRIMARY KEY(project,path,seq));
CREATE INDEX IF NOT EXISTS rag_pending ON rag_units(project) WHERE vector IS NULL;
CREATE INDEX IF NOT EXISTS rag_totals ON rag_units(project,kind,length(vector));
CREATE INDEX IF NOT EXISTS rag_digest ON rag_units(project,digest);
"""


def clear(db, pid):
    for table in ("rag_units", "rag_files", "rag_projects"):
        db.execute("DELETE FROM " + table + " WHERE project=?", (pid,))


def fingerprint(pin):
    return memory.sha(VERSION + repr(pin))


def keywords(text):
    return {
        hashlib.sha256(word.encode()).hexdigest()[:16] for word in structure.terms(text)
    }


def manifest(git, rev, exclude, game):
    files = {}
    skipped = 0
    for name, oid, size in file_view.entries(git, exclude, game, rev):
        if not structure.suitable(name, exclude, game):
            continue
        if (
            size > MAX_FILE
            and PurePosixPath(name).suffix.lower() not in structure.ASSET
        ):
            skipped += 1
            continue
        require(git_safe.HASH.fullmatch(oid), "invalid blob")
        files[name] = (oid, size)
    return files, skipped


def blobs(git, entries):
    if not entries:
        return {}
    size = sum(n for _, _, n in entries)
    require(
        size <= PAGE_BYTES
        and all(git_safe.HASH.fullmatch(oid) for _, oid, _ in entries),
        "invalid page",
    )
    raw = git.git(
        "cat-file",
        "--batch",
        data=b"".join(oid.encode() + b"\n" for _, oid, _ in entries),
        limit=size + 128 * len(entries),
    )
    pos = 0
    out = {}
    for path, oid, n in entries:
        header = f"{oid} blob {n}\n".encode()
        require(raw.startswith(header, pos), "invalid header")
        pos += len(header)
        require(raw[pos + n : pos + n + 1] == b"\n", "invalid blob")
        out[path] = raw[pos : pos + n]
        pos += n + 1
    require(pos == len(raw), "invalid batch")
    return out


def describe(row, lines):
    """Text for embedding exists only in memory. Persist its digest and term hashes."""
    symbol = row["symbol"]
    start = row["line"] - 1
    sample = " ".join(" ".join(lines[start : min(row["end_line"], start + 5)]).split())[
        :192
    ]
    label = " ".join([row["path"][-88:], symbol, *row["refs"][:6], sample])[:320]
    row["digest"] = memory.sha(VERSION + label)
    row["text"] = label
    return row


def compile_page(values, *, syntax=True):
    parsed = structure.extract(values, syntax=syntax)
    for path, rows in parsed.items():
        lines = values[path].decode().splitlines()
        for row in rows:
            describe(row, lines)
    return parsed


def parse_page(git, page, *, syntax=True):
    code = []
    result = {}
    for name, oid, size in page:
        if PurePosixPath(name).suffix.lower() in structure.ASSET:
            result[name] = [
                describe(
                    {
                        "path": name,
                        "kind": "asset",
                        "line": 1,
                        "end_line": 1,
                        "symbol": PurePosixPath(name).stem,
                        "refs": [],
                    },
                    [],
                )
            ]
        else:
            code.append((name, oid, size))
    result.update(compile_page(blobs(git, code), syntax=syntax))
    return result


def page_of(entries):
    total = 0
    page = []
    for path, oid, size in entries:
        if PurePosixPath(path).suffix.lower() not in structure.ASSET:
            total += size
        if total > PAGE_BYTES or len(page) >= PAGE:
            break
        page.append((path, oid, size))
    return page


def check_policy(e):
    require(e.cfg.agent_rag, "RAG disabled")
    if getattr(e, "live_memory_config", False):
        from .policy import load

        require(load().model_dump() == e.cfg.model_dump(), "configuration changed")


async def validate(e, pid, pin, rev, client=False):
    current, _, git, _ = memory.scope(e, pid, client)
    require(
        current == pin and await memory.bounded_read(memory.head, git) == rev,
        "stale revision",
    )
    check_policy(e)
    require(memory.scope(e, pid, client)[0] == pin, "scope changed")


def reconcile(e, pid, stamp, rev, entries, skipped):
    with e.transaction():
        last = e.db.execute(
            "SELECT pin FROM rag_projects WHERE project=?", (pid,)
        ).fetchone()
        if not last or last[0] != stamp:
            clear(e.db, pid)
        old = {
            r[0]: r[1]
            for r in e.db.execute(
                "SELECT path,oid FROM rag_files WHERE project=?", (pid,)
            )
        }
        changed = [
            (pid, k) for k, v in old.items() if k not in entries or entries[k][0] != v
        ]
        e.db.executemany("DELETE FROM rag_units WHERE project=? AND path=?", changed)
        e.db.executemany("DELETE FROM rag_files WHERE project=? AND path=?", changed)
        e.db.executemany(
            "INSERT INTO rag_files VALUES(?,?,?,?,'pending')",
            ((pid, k, oid, n) for k, (oid, n) in entries.items() if old.get(k) != oid),
        )
        e.db.execute(
            "INSERT OR REPLACE INTO rag_projects VALUES(?,?,?,?,?,?)",
            (pid, stamp, rev, time.time(), len(entries), skipped),
        )


def metadata(row):
    # No prose, code bodies, user questions or model responses in the index.
    symbol = (
        row["symbol"]
        if row["kind"] in {"code", "test"}
        and re.fullmatch(r"[^\W\d]\w{0,79}", row["symbol"])
        else ""
    )
    return (
        row["kind"],
        row["line"],
        row["end_line"],
        symbol,
        json.dumps(row["refs"]),
        json.dumps(sorted(keywords(row["text"]))[:80]),
        row["digest"],
    )


def prepared(git, page):
    try:
        values = parse_page(git, page)
    except (subprocess.SubprocessError, ValueError, OSError):
        # A broken grammar/page must not starve the rest of the repository.
        # Retry without the native reader, keeping the same text and path filters.
        values = parse_page(git, page, syntax=False)
    return {
        name: [metadata(r) for r in units if memory.safe(r["text"])]
        for name, units in values.items()
    }


def fresh(e, pid, pin, rev):
    return bool(
        e.db.execute(
            "SELECT 1 FROM rag_projects WHERE project=? AND pin=? AND revision=?",
            (pid, fingerprint(pin), rev),
        ).fetchone()
    )


async def refresh(e, pid, *, client=False):
    pending = getattr(e, "rag_refresh", {})
    e.rag_refresh = pending
    if pid in pending:
        await pending[pid].wait()
        return 0
    pending[pid] = asyncio.Event()
    try:
        check_policy(e)
        return await refresh_page(e, pid, client)
    finally:
        pending.pop(pid).set()


async def refresh_page(e, pid, client):
    pin, _, git, game = memory.scope(e, pid, client)
    rev = await memory.bounded_read(memory.head, git)
    if not fresh(e, pid, pin, rev):
        entries, skipped = await memory.bounded_read(manifest, git, rev, pin[4], game)
        await validate(e, pid, pin, rev, client)
        reconcile(e, pid, fingerprint(pin), rev, entries, skipped)
    page = page_of(
        e.db.execute(
            "SELECT path,oid,size FROM rag_files WHERE project=? AND state='pending' ORDER BY path LIMIT ?",
            (pid, PAGE),
        )
    )
    if page:
        data = await memory.bounded_read(prepared, git, page)
        await validate(e, pid, pin, rev, client)
        require(fresh(e, pid, pin, rev), "stale page")
        with e.transaction():
            for path, oid, _ in page:
                units = data.get(path, [])
                if not e.db.execute(
                    "UPDATE rag_files SET state=? WHERE project=? AND path=? AND oid=? AND state='pending'",
                    ("ready" if units else "skipped", pid, path, oid),
                ).rowcount:
                    continue
                e.db.executemany(
                    "INSERT INTO rag_units VALUES(?,?,?,?,?,?,?,?,?,?,NULL)",
                    ((pid, path, i, *u) for i, u in enumerate(units)),
                )
    e.db.execute(
        "UPDATE rag_projects SET checked=? WHERE project=?", (time.time(), pid)
    )
    return len(page)


def labels_for(git, page, rows):
    """Reuse the stored spans. Do not fork another parser for each vector batch."""
    files = blobs(
        git,
        [
            entry
            for entry in page
            if PurePosixPath(entry[0]).suffix.lower() not in structure.ASSET
        ],
    )
    return recover_labels(files, rows, {path for path, _, _ in page})


def recover_labels(files, rows, active):
    lines = {name: blob.decode().splitlines() for name, blob in files.items()}
    labels = {}
    for rec in rows:
        path = rec["path"]
        if path not in active:
            continue
        row = dict(rec)
        if isinstance(row["refs"], str):
            row["refs"] = json.loads(row["refs"])
        source = lines.get(path, [])
        # Reconstruct the ephemeral label with a validated heading or filename.
        guesses = [row["symbol"], PurePosixPath(path).stem]
        if row["line"] <= len(source):
            guesses.append(source[row["line"] - 1].strip("# ")[:100])
        for name in guesses:
            label = describe(row | {"symbol": name}, source)
            if label["digest"] == row["digest"] and memory.safe(label["text"]):
                labels[row["digest"]] = label["text"]
                break
    return labels


async def fill(e, pid):
    """Recreate only the next unembedded page, then commit if the binding still holds."""
    if (
        not local_order.enabled(e)
        or local_order.NPU.locked()
        or not local_order.present()
        or e.options()["paused"]
    ):
        return 0
    pin, _, git, _ = memory.scope(e, pid, False)
    rev = await memory.bounded_read(memory.head, git)
    if not fresh(e, pid, pin, rev):
        return 0
    rows = e.db.execute(
        """SELECT u.path,f.oid,f.size,u.digest,u.line,u.last AS end_line,u.symbol,u.refs FROM rag_units u JOIN rag_files f USING(project,path)
       WHERE u.project=? AND u.vector IS NULL ORDER BY u.rowid LIMIT ?""",
        (pid, memory.BATCH),
    ).fetchall()
    if not rows:
        return 0
    page = page_of(dict.fromkeys((r[0], r[1], r[2]) for r in rows))
    labels = await memory.bounded_read(labels_for, git, page, rows)
    missing = {
        r["digest"] for r in rows if r["path"] in {p[0] for p in page}
    } - labels.keys()
    if missing:
        await validate(e, pid, pin, rev)
        with e.transaction():
            e.db.executemany(
                "UPDATE rag_units SET vector=X'' WHERE project=? AND digest=? AND vector IS NULL",
                ((pid, d) for d in missing),
            )
    if not labels or local_order.NPU.locked():
        return 0
    async with asyncio.timeout(35):
        vectors = await memory.embed(
            [{"text": text, "task": "document"} for text in labels.values()]
        )
    await validate(e, pid, pin, rev)
    require(fresh(e, pid, pin, rev), "stale embedding")
    with e.transaction():
        e.db.executemany(
            "UPDATE rag_units SET vector=? WHERE project=? AND digest=?",
            ((v, pid, d) for d, v in zip(labels, vectors, strict=True)),
        )
    return len(labels)


async def sweep(e):
    # A registered root is not permission. Reconcile one small page per turn.
    if e.options()["paused"]:
        return
    order = getattr(e, "rag_due", {})
    e.rag_due = order
    now = time.monotonic()
    projects = [
        row[0]
        for row in e.db.execute(
            "SELECT id FROM registry UNION SELECT project FROM rag_projects"
        )
    ]
    for pid in sorted(projects, key=lambda k: order.get(k, 0)):
        if order.get(pid, 0) > now:
            continue
        order[pid] = now + 120
        try:
            if not e.cfg.agent_rag or not registry.permit(e, pid):
                clear(e.db, pid)
                continue
            try:
                memory.scope(e, pid, False)
            except ERRORS:
                clear(e.db, pid)
                continue
            if await refresh(e, pid):
                order[pid] = now + 1
            return pid
        except ERRORS:
            continue


async def monitor(e):
    while True:
        await asyncio.sleep(12 if local_order.battery() else 3)
        try:
            if getattr(e, "live_memory_config", False):
                from .policy import load

                cfg = load()
                require(cfg.state == e.root, "state changed")
                e.cfg = cfg
            await sweep(e)
        except ERRORS:
            continue


def interactive(e):
    # Let an explicit search finish and leave room for follow-up searches.
    e.rag_idle_after = time.monotonic() + 25


def idle(e):
    return not (
        not e.cfg.agent_rag
        or e.options()["paused"]
        or getattr(e, "live", {})
        or getattr(e, "memory_busy", set())
        or time.monotonic() < getattr(e, "rag_idle_after", 0)
        or not local_order.present()
        or local_order.NPU.locked()
    )


async def encode_pending(e):
    last = {}
    delay = 8
    while True:
        await asyncio.sleep(max(30 if local_order.battery() else 8, delay))
        if not idle(e):
            delay = 8
            continue
        pending = [
            p
            for (p,) in e.db.execute(
                "SELECT DISTINCT project FROM rag_units WHERE vector IS NULL"
            )
        ]
        if not pending:
            continue
        pid = min(pending, key=lambda k: last.get(k, 0))
        last[pid] = time.monotonic()
        start = time.monotonic()
        try:
            await fill(e, pid)
            # Back off in proportion to measured hardware time, even on AC.
            delay = 3 * (time.monotonic() - start)
        except ERRORS:
            delay = 60

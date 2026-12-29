"""Incremental, project-bound navigation metadata for the existing memory service."""

import asyncio
import hashlib
import json
import re
import sqlite3
import subprocess
import time
from pathlib import PurePosixPath

from . import (
    embedding_profiles,
    file_view,
    folder_index,
    git_safe,
    lab_workloads,
    local_order,
    memory,
    registry,
    structure,
)
from .policy import require
from .store import contended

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
SCHEMA = (
    folder_index.SCHEMA
    + """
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
CREATE INDEX IF NOT EXISTS rag_embedding_order ON rag_units(
 project,(kind='asset'),seq,
 CASE kind WHEN 'architecture' THEN 0 WHEN 'decision' THEN 1 WHEN 'doc' THEN 2 ELSE 3 END
) WHERE vector IS NULL;
CREATE INDEX IF NOT EXISTS rag_totals ON rag_units(project,kind,length(vector));
CREATE INDEX IF NOT EXISTS rag_digest ON rag_units(project,digest);
"""
)


def epoch(e, pid):
    from .index_versions import alias

    return alias(e.db, pid)[0]


def clear(db, pid):
    from .index_versions import invalidate

    invalidate(db, pid)
    for table in ("rag_units", "rag_files", "rag_projects"):
        db.execute("DELETE FROM " + table + " WHERE project=?", (pid,))


def fingerprint(pin):
    return memory.sha(VERSION + repr(pin))


def keywords(text):
    return {
        hashlib.sha256(word.encode()).hexdigest()[:16] for word in structure.terms(text)
    }


def manifest(git, rev, exclude, game):
    if isinstance(git, folder_index.Snapshot):
        require(git.head() == rev, "folder changed")
        return {name: (oid, size) for name, oid, size in git.entries()}, git.skipped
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
    if isinstance(git, folder_index.Snapshot):
        return {name: git.read(name, oid, n) for name, oid, n in entries}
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
    current, _, git, _ = folder_index.source(e, pid, client)
    require(
        current == pin and await memory.bounded_read(memory.head, git) == rev,
        "stale revision",
    )
    check_policy(e)
    require(folder_index.source(e, pid, client)[0] == pin, "scope changed")


def reconcile(e, pid, stamp, rev, entries, skipped):
    with e.transaction():
        last = e.db.execute(
            "SELECT pin,revision FROM rag_projects WHERE project=?", (pid,)
        ).fetchone()
        if not last or last[0] != stamp:
            clear(e.db, pid)
        elif last[1] != rev:
            from .index_versions import revision_changed

            revision_changed(e, pid)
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
        require(embedding_profiles.compatible(e), "incompatible index")
        return await refresh_page(e, pid, client)
    finally:
        pending.pop(pid).set()


async def refresh_page(e, pid, client):
    pin, _, git, game = folder_index.source(e, pid, client)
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


def next_batch(root, pid):
    """Cover new files before deepening a file. Keep large scans off the daemon loop."""
    from contextlib import closing

    with closing(
        sqlite3.connect(
            (root / "state.sqlite").as_uri() + "?mode=ro", uri=True, timeout=0.5
        )
    ) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            """WITH batch AS MATERIALIZED (
        SELECT u.project,u.path,u.digest,u.line,u.last AS end_line,u.symbol,u.refs
        FROM rag_units u INDEXED BY rag_embedding_order
        WHERE u.project=? AND u.vector IS NULL
        ORDER BY (u.kind='asset'),u.seq,
          CASE u.kind WHEN 'architecture' THEN 0 WHEN 'decision' THEN 1 WHEN 'doc' THEN 2 ELSE 3 END,
          u.rowid LIMIT ?)
        SELECT b.path,f.oid,f.size,b.digest,b.line,b.end_line,b.symbol,b.refs
        FROM batch b CROSS JOIN rag_files f USING(project,path)
        WHERE f.state='ready'""",
            (pid, memory.BATCH),
        ).fetchall()


async def fill(e, pid, *, background=False):
    """Recreate only the next unembedded page, then commit if the binding still holds."""
    if (
        not embedding_profiles.compatible(e)
        or not local_order.enabled(e)
        or local_order.NPU.locked()
        or not local_order.present()
        or e.options()["paused"]
    ):
        return 0
    pin, _, git, _ = folder_index.source(e, pid, False)
    rev = await memory.bounded_read(memory.head, git)
    if not fresh(e, pid, pin, rev):
        return 0
    from . import index_versions as versions

    generation = epoch(e, pid)
    pending = versions.trial(e.db, pid)
    if pending and not versions.expire(e, pid, pending):
        if pending["state"] == "BUILDING":
            try:
                return await versions.advance(
                    e, pid, pending, pin, rev, git, background=background
                )
            except lab_workloads.Busy:
                return 0
            except ERRORS as exc:
                # Only contention is retryable. An integrity failure must
                # still invalidate the build with its normal audit event.
                if isinstance(exc, sqlite3.Error) and contended(exc):
                    return 0
                with versions.immediate(e):
                    if (
                        epoch(e, pid) == generation
                        and versions.trial(e.db, pid) == pending
                    ):
                        e.db.execute(
                            "UPDATE atlas_trial SET state='FAILED' WHERE project=?",
                            (pid,),
                        )
                        versions.emit(
                            e,
                            pid,
                            pending | {"state": "FAILED"},
                            "INDEX_VALIDATION_FAILED",
                        )
                raise
        if pending["state"] in ("READY", "EVALUATED", "ACTIVE"):
            return 0
    generation = epoch(e, pid)
    rows = await memory.bounded_read(next_batch, e.root, pid)
    require(epoch(e, pid) == generation and fresh(e, pid, pin, rev), "stale batch")
    if not rows:
        return 0
    page = page_of(dict.fromkeys((r[0], r[1], r[2]) for r in rows))
    labels = await memory.bounded_read(labels_for, git, page, rows)
    missing = {
        r["digest"] for r in rows if r["path"] in {p[0] for p in page}
    } - labels.keys()
    if missing:
        await validate(e, pid, pin, rev)
        require(epoch(e, pid) == generation, "index switched")
        with versions.immediate(e):
            e.db.executemany(
                "UPDATE rag_units SET vector=X'' WHERE project=? AND digest=? AND vector IS NULL",
                ((pid, d) for d in missing),
            )
    if not labels or local_order.NPU.locked():
        return 0

    async def guard():
        await memory.pre_dispatch(e, pid, pin, rev, False)
        check_policy(e)
        require(
            epoch(e, pid) == generation and fresh(e, pid, pin, rev), "index switched"
        )
        if background and not idle(e):
            raise lab_workloads.Busy()

    async with asyncio.timeout(35):
        vectors = await memory.leased_embed(
            e,
            [{"text": text, "task": "document"} for text in labels.values()],
            priority=2,
            guard=guard,
        )
    await validate(e, pid, pin, rev)
    require(
        epoch(e, pid) == generation
        and embedding_profiles.compatible(e)
        and fresh(e, pid, pin, rev),
        "stale embedding",
    )
    with versions.immediate(e):
        e.db.executemany(
            "UPDATE rag_units SET vector=? WHERE project=? AND digest=?",
            ((v, pid, d) for d, v in zip(labels, vectors, strict=True)),
        )
    return len(labels)


async def sweep(e):
    # A registered root is not permission. Reconcile one small page per turn.
    if e.options()["paused"]:
        return
    from . import index_versions as versions

    for (key,) in e.db.execute(
        "SELECT project FROM atlas_trial WHERE state!='ACTIVE'"
    ).fetchall():
        versions.expire(e, key, versions.trial(e.db, key))
    order = getattr(e, "rag_due", {})
    e.rag_due = order
    now = time.monotonic()
    projects = [
        row[0]
        for row in e.db.execute(
            """SELECT id FROM registry UNION SELECT project FROM rag_projects
            UNION SELECT 'folder:' || project FROM folder_grants"""
        )
    ]
    for pid in sorted(projects, key=lambda k: order.get(k, 0)):
        if order.get(pid, 0) > now:
            continue
        order[pid] = now + 120
        try:
            if pid.startswith(folder_index.PREFIX):
                project = pid.removeprefix(folder_index.PREFIX)
                if not folder_index.available(e, project):
                    folder_index.purge(e, project)
                    continue
            elif not e.cfg.agent_rag or not registry.permit(e, pid):
                clear(e.db, pid)
                continue
            try:
                folder_index.source(e, pid, False)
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
    # Only interactive encoder dispatches reserve time for follow-up searches.
    e.rag_idle_after = time.monotonic() + 25


def idle(e):
    return not (
        not e.cfg.agent_rag
        or e.options()["paused"]
        or getattr(e, "live", {})
        or getattr(e, "memory_busy", set())
        or not local_order.enabled(e)
        or time.monotonic()
        < max(getattr(e, "rag_idle_after", 0), getattr(e, "rag_encoder_retry", 0))
        or any(
            r.priority < 2 and not r.response.done()
            for r in getattr(e, "semantic_queue", ())
        )
        or not local_order.present()
        or local_order.NPU.locked()
        or lab_workloads.reason(e, "NPU")
    )


async def encode_turn(e, last, retry):
    """One scheduling decision, with independent project failure deadlines."""
    if not idle(e):
        return 8
    pending = {
        p
        for (p,) in e.db.execute(
            """SELECT DISTINCT project FROM rag_units WHERE vector IS NULL AND project NOT IN
                (SELECT project FROM atlas_trial WHERE state IN ('READY','EVALUATED','ACTIVE'))
                UNION SELECT project FROM atlas_trial WHERE state='BUILDING'"""
        )
    }
    start = time.monotonic()
    for pid in last.keys() - pending:
        last.pop(pid)
        retry.pop(pid, None)
    eligible = (pid for pid in pending if retry.get(pid, 0) <= start)
    pid = min(eligible, key=lambda k: (last.get(k, 0), k), default=None)
    if pid is None:
        return 8
    last[pid] = start
    retry.pop(pid, None)
    try:
        await fill(e, pid, background=True)
    except lab_workloads.Busy:
        pass
    except ERRORS as exc:
        if not isinstance(exc, sqlite3.Error) or not contended(exc):
            retry[pid] = time.monotonic() + 60
    # Keep the hardware duty cycle even if a snapshot changed during encoding.
    return max(8, 3 * (time.monotonic() - start))


async def encode_pending(e):
    last, retry = {}, {}
    delay = 8
    while True:
        await asyncio.sleep(max(30 if local_order.battery() else 8, delay))
        try:
            delay = await encode_turn(e, last, retry)
        except sqlite3.OperationalError as exc:
            # A transient lock while reading policy or enumerating projects
            # must not terminate the daemon's supervised indexing loop.
            if not contended(exc):
                raise
            delay = 8

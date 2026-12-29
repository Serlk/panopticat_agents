"""One disposable, read-only view of the existing ledger per dashboard refresh."""

import asyncio
import hashlib
import json
import re
import sqlite3
import stat
import time
from contextlib import asynccontextmanager, closing
from itertools import groupby

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from . import board, delivery, rag_advisor, semantic_preflight, supervision, usage
from .events import Bus
from .policy import require
from .store import SUMMARY_BODY

MAX_REQUESTS = 8
MAX_BLOCKS = 64
MIN_WIDTH = 32
BLOCK_QUERY = f"SELECT id,project,{SUMMARY_BODY},rowid FROM jobs ORDER BY rowid DESC"


def requested_blocks(previous):
    """Only explicit b1 requests may receive partial worker groups."""
    if len(previous) > 2 + MAX_BLOCKS * 33:
        return None
    version, *tokens = previous.split(",")
    if (
        version != "b1"
        or len(tokens) > MAX_BLOCKS
        or not all(re.fullmatch("[0-9a-f]{32}", token) for token in tokens)
    ):
        return None
    return set(tokens)


def identity(path):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path, "unsafe state"
    )
    return info.st_dev, info.st_ino


def records(db):
    # A profile change outside the web client may leave registry.info and
    # every global setting untouched. Include the version of every grant.
    return [
        dict(row)
        for row in db.execute("""
            SELECT r.*, COALESCE((SELECT version FROM profiles
              WHERE project = r.id ORDER BY version DESC LIMIT 1),0) AS profile_version
            FROM registry AS r ORDER BY r.rowid
        """)
    ]


class Refresh:
    """Serialize heavy snapshots, including work still running after disconnect."""

    def __init__(self, root):
        self.path = root / "state.sqlite"
        self.pin = identity(self.path)
        self.lock = asyncio.Lock()
        self.pending = 0
        self.generation = 0
        self.until = 0
        self.registry = None
        self.metadata = []

    def invalidate(self):
        self.generation += 1
        self.until = 0

    @asynccontextmanager
    async def admit(self):
        if self.pending >= MAX_REQUESTS:
            raise HTTPException(429, headers={"Retry-After": "1"})
        self.pending += 1
        try:
            async with self.lock:
                yield
        finally:
            self.pending -= 1

    async def project_rows(self, records, cfg, project):
        if time.monotonic() >= self.until or self.registry != records:
            generation = self.generation
            result = await offload(project, records, cfg)
            if generation != self.generation:
                raise HTTPException(409, "monitor changed")
            self.metadata = result
            self.registry = records
            self.until = time.monotonic() + 8
        return self.metadata


async def offload(fn, *args, cancel=None):
    work = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        if cancel is not None:
            cancel.set()
        # A cancelled Future cannot stop a running SQLite reader. Keep its
        # place until it has actually closed, even on repeated cancellation.
        while not work.done():
            try:
                await asyncio.wait({work})
            except asyncio.CancelledError:
                continue
        if not work.cancelled():
            work.exception()
        raise


class History:
    """Only these reads are available to the projections. No Engine in this thread."""

    def __init__(self, db, cfg, state, fingerprint=None, *, blocks=False):
        self.db = db
        self.cfg = cfg
        (
            self.supervision_tick,
            self.supervision_state,
            self.rag_state,
            self.rag_meter_error,
        ) = state
        self.jobs = []
        self.by_id = {}
        self.positions = {}
        self.digests = {}
        # No monitor field reads the private output manifest. Keep every other
        # field bound to the block version. Avoid decoding thousands of receipts
        # in Python even when fetching a fresh page of an unchanged dashboard.
        query = (
            BLOCK_QUERY
            if blocks
            else "SELECT id,project,body FROM jobs ORDER BY rowid DESC"
        )
        for row in db.execute(query):
            key, pid, body = row[:3]
            task = json.loads(body)
            require(
                (task["project"], task["task_id"]) == (pid, key),
                "job identity mismatch",
            )
            if blocks and not task.get("cleaned"):
                self.positions[key] = row[3]
                self.digests[key] = hashlib.sha256(body.encode()).digest()
            elif not blocks and fingerprint is not None:
                # Bind the full ordered ledger, even when timestamps or row counts repeat.
                data = body.encode()
                fingerprint.update(len(data).to_bytes(8))
                fingerprint.update(data)
            self.jobs.append(task)
            self.by_id[key] = task

    def all(self):
        return self.jobs

    def get(self, key):
        require(key in self.by_id, "unknown task")
        return self.by_id[key]


def strata_counts(jobs):
    active = queued = 0
    for job in jobs:
        if job.get("provider") == "strata":
            active += int(job["status"] == "RUNNING" and job["owner"] == "strata")
            queued += int(
                job["status"] in {"QUEUED", "WAITING_FOR_PROVIDER"}
                and not delivery.ambiguous(job)
            )
    return active, queued


def worker_ranges(positions, links):
    # Store.save replaces a row, moving it to the front. Boundaries based on
    # rowid don't slide with it. Join only as many older sibling ranges as
    # necessary so the 65th range doesn't invalidate every cached block.
    def bucket(link):
        return (positions[link["task_id"]] - 1) // MIN_WIDTH

    ranges = [(key, list(group)) for key, group in groupby(links, key=bucket)]
    while len(ranges) > MAX_BLOCKS:
        excess = len(ranges) - MAX_BLOCKS
        older = []
        for key, rows in reversed(ranges):
            parent = key // 2
            if excess and older and older[-1][0] == parent:
                older[-1][1][:0] = rows
                excess -= 1
            else:
                older.append((parent, rows))
        ranges = older[::-1]
    return [members for _, members in ranges]


def grouped_workers(source, view, links, fingerprint, known):
    """Match immutable groups without retaining a history cache in the daemon."""
    blocks = []
    for members in worker_ranges(source.positions, links):
        stamp = fingerprint.copy()
        for link in members:
            stamp.update(source.digests[link["task_id"]])
        # Include the ordered, already authorized related reads and resolved
        # parents. A target outside this block can change either of them.
        stamp.update(json.dumps(members, sort_keys=True).encode())
        version = stamp.hexdigest()
        block = {"version": version, "count": len(members)}
        if version not in known:
            block["tasks"] = [
                view(source.get(link["task_id"]), source.cfg) | link for link in members
            ]
        blocks.append(block)
    return blocks


def task_fields(source, view, grants, control, fingerprint, previous, known):
    """Only worker views are stable. Always resolve live cards, retries and receipts."""
    if fingerprint is None:
        workers = semantic_preflight.project_views(source, view, grants)
        return {"tasks": board.project_tasks(source, workers)}

    # Resolve planning links in the same snapshot. They are the only fields
    # board.project_tasks adds to the workers (including retry reparenting).
    if known is not None:
        # Project the relationships against the entire snapshot before deciding
        # which groups require the expensive view() and JSON serialization.
        links = semantic_preflight.project_views(
            source, lambda row, cfg: {"task_id": row["task_id"]}, grants
        )
    else:
        links = [
            {"task_id": row["task_id"]} for row in source.jobs if not row.get("cleaned")
        ]
    rows = board.project_tasks(source, links)
    # center.view reads only the task and whether its project has a test.
    # Related reads additionally depend on the complete current set of grants.
    tests = sorted(pid for pid, p in source.cfg.allowed_projects.items() if p.test)
    if known is not None:
        fingerprint.update(
            json.dumps(["b1", control, tests, grants], sort_keys=True).encode()
        )
        return {
            "worker_blocks": grouped_workers(source, view, links, fingerprint, known),
            "worker_count": len(links),
            "cards": rows[len(links) :],
        }
    parents = [row for row in links if row.get("parent_id") is not None]
    fingerprint.update(
        json.dumps([control, tests, grants, parents], sort_keys=True).encode()
    )
    version = fingerprint.hexdigest()
    fields = {"worker_snapshot": version, "worker_count": len(links)}
    if previous == version:
        return fields | {"cards": rows[len(links) :]}

    workers = semantic_preflight.project_views(source, view, grants)
    for worker, link in zip(workers, links, strict=True):
        require(worker["task_id"] == link["task_id"], "worker order changed")
        worker.update(link)
    return fields | {"tasks": workers + rows[len(links) :]}


def render(path, pin, cfg, state, control, live, view, snapshot, pins, grants):
    require(identity(path) == pin, "database changed")
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.5)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        # No ledger, grants or rendered response retained across requests.
        previous = snapshot[1] if snapshot else None
        known = requested_blocks(previous) if snapshot else None
        fingerprint = (
            hashlib.blake2s(
                key=snapshot[0], digest_size=16 if known is not None else 32
            )
            if snapshot
            else None
        )
        source = History(db, cfg, state, fingerprint, blocks=known is not None)
        if live["strata"] is not None:
            active, queued = strata_counts(source.jobs)
            live["strata"]["active"] += active
            live["strata"]["queued"] = queued
        latest = dict(
            db.execute(
                "SELECT project_id,MAX(timestamp) FROM events GROUP BY project_id"
            )
        )
        for project in live["projects"]:
            project["last_activity"] = latest.get(project["id"])
        result = {
            **live,
            "codex_usage": usage.codex_usage(source),
            "model_usage": usage.breakdown(source, control=control),
            "worker_comparison": usage.comparison(
                source.jobs, pins=pins if control else None
            ),
            "rag_usage": usage.rag_report(source, source.jobs),
            "supervision": supervision.status(source),
            **task_fields(
                source,
                view,
                grants or {},
                control,
                fingerprint,
                previous,
                known,
            ),
            "request_events": dict(
                db.execute(
                    "SELECT event_type, COUNT(*) FROM events WHERE event_type IN ('TASK_STARTED','TURN_STARTED','TOOL_STARTED') GROUP BY event_type"
                )
            ),
            "events": [
                row
                for row in Bus.events(source, latest=True, limit=120)
                if control or not row["event_type"].startswith("LAB_")
            ],
        }
        if control and cfg.agent_rag:
            result["rag_advisor"] = rag_advisor.dashboard(source, history=source.jobs)
        db.rollback()
    # Drop raw ledger entries before allocating the serialized response.
    del source
    require(identity(path) == pin, "database changed")
    return JSONResponse(result)

"""Authenticated local projection of a revision-bound RAG vector sample."""

import asyncio
import heapq
import math
import sqlite3
import time
from contextlib import closing

from fastapi import HTTPException, Request
from pydantic import Field

from . import atlas, local_order, memory
from .policy import Strict, require

SAMPLE = 192
NEIGHBORS = 5


class MapRequest(Strict):
    query: str = Field(default="", max_length=240)


def component(matrix, previous):
    """Power iteration on the centred Gram matrix, with orthogonal deflation."""
    n = len(matrix)
    diagonal = [
        row[i] - sum(lam * u[i] ** 2 for lam, u in previous)
        for i, row in enumerate(matrix)
    ]
    if max(diagonal) < 1e-10:
        return 0.0, [0.0] * n
    seed = diagonal.index(max(diagonal))
    x = [float(i == seed) for i in range(n)]
    for _ in range(32):
        y = [math.sumprod(row, x) for row in matrix]
        for _, u in previous:
            projection = math.sumprod(y, u)
            y = [a - projection * b for a, b in zip(y, u, strict=True)]
        length = math.hypot(*y)
        if length < 1e-10:
            return 0.0, [0.0] * n
        y = [a / length for a in y]
        converged = math.sumprod(x, y) > 1 - 1e-10
        x = y
        if converged:
            break
    return max(0.0, math.sumprod(x, [math.sumprod(row, x) for row in matrix])), x


def project(records, query=None):
    """Fit PCA on documents only. The optional query shares the same two axes."""
    if not records:
        return [], 0.0
    vectors = [v for _, v in records]
    n = len(vectors)
    if query is not None:
        vectors.append(query)
    sim = [[math.sumprod(u, v) for v in vectors] for u in vectors]
    means = [sum(row[:n]) / n for row in sim]
    mean = sum(means[:n]) / n
    centered = [
        [v - means[i] - means[j] + mean for j, v in enumerate(row[:n])]
        for i, row in enumerate(sim)
    ]
    total = sum(centered[i][i] for i in range(n))
    axes = []
    coordinates = []
    for _ in range(2):
        lam, u = component(centered[:n], axes)
        axes.append((lam, u))
        coords = [a * math.sqrt(lam) for a in u]
        if query is not None:
            coords.append(
                math.sumprod(centered[n], u) / math.sqrt(lam) if lam > 1e-10 else 0
            )
        coordinates.append(coords)
    points = []
    for i, row in enumerate(sim):
        nearest = heapq.nlargest(
            NEIGHBORS, (j for j in range(n) if j != i), key=row.__getitem__
        )
        points.append(
            (records[i][0] if i < n else {"kind": "query"})
            | {
                "x": round(coordinates[0][i], 7),
                "y": round(coordinates[1][i], 7),
                "neighbors": [
                    {"index": j, "cosine": round(min(1, max(-1, row[j])), 5)}
                    for j in nearest
                ],
            }
        )
    explained = min(1, sum(lam for lam, _ in axes) / total) if total > 1e-10 else 0
    return points, round(explained, 5)


def snapshot(root, pid, stamp, revision, query):
    """Bounded memory. Include the closest documents across the entire encoded set."""
    uri = (root / "state.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as db:
        db.row_factory = sqlite3.Row
        deadline = time.monotonic() + 8
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        db.execute("BEGIN")
        require(
            db.execute(
                "SELECT 1 FROM rag_projects WHERE project=? AND pin=? AND revision=?",
                (pid, stamp, revision),
            ).fetchone(),
            "index changed",
        )
        total, encoded = db.execute(
            "SELECT count(*), count(*) FILTER(WHERE length(vector)=1024) FROM rag_units WHERE project=?",
            (pid,),
        ).fetchone()
        count = min(SAMPLE, encoded)
        positions = {int((i + 0.5) * encoded / count) for i in range(count)}
        sample = []
        nearest = []
        for i, row in enumerate(
            db.execute(
                """SELECT path,kind,symbol,line,last AS end_line,vector FROM rag_units
                WHERE project=? AND length(vector)=1024 ORDER BY path,seq""",
                (pid,),
            )
        ):
            if i not in positions and query is None:
                continue
            if i % 256 == 0:
                require(time.monotonic() < deadline, "map timeout")
            item = dict(row)
            v = memory.unpack(item.pop("vector"))
            if i in positions:
                sample.append((i, item, v))
            if query is not None:
                entry = (math.sumprod(query, v), i, item, v)
                if len(nearest) < NEIGHBORS:
                    heapq.heappush(nearest, entry)
                else:
                    heapq.heappushpop(nearest, entry)
        selected = {i: (r, v) for _, i, r, v in nearest}
        for i, r, v in sample:
            if len(selected) >= SAMPLE:
                break
            selected[i] = (r, v)
    points, explained = project([selected[i] for i in sorted(selected)], query)
    return {
        "total": total,
        "encoded": encoded,
        "points": points,
        "explained": explained,
    }


async def view(e, pid, query):
    require(not getattr(e, "mapping", False), "map busy")
    e.mapping = True
    try:
        if not e.cfg.agent_rag:
            return {"status": "DISABLED"}
        pin, _, git, _ = memory.scope(e, pid, False)
        rev = await memory.bounded_read(memory.head, git)
        if not atlas.fresh(e, pid, pin, rev):
            return {"status": "PENDING"}
        vector = None
        if query:
            require(memory.safe(query), "unsafe query")
            if (
                not local_order.enabled(e)
                or not local_order.present()
                or e.options()["paused"]
            ):
                return {"status": "OFFLINE"}
            if not e.db.execute(
                "SELECT 1 FROM rag_units WHERE project=? AND length(vector)=1024 LIMIT 1",
                (pid,),
            ).fetchone():
                return {"status": "PENDING"}
            atlas.interactive(e)
            await atlas.validate(e, pid, pin, rev)
            try:
                async with asyncio.timeout(18):
                    (blob,) = await memory.embed([{"task": "query", "text": query}])
                vector = memory.unpack(blob)
            except atlas.ERRORS:
                return {"status": "OFFLINE"}
        report = await memory.bounded_read(
            snapshot, e.root, pid, atlas.fingerprint(pin), rev, vector
        )
        await atlas.validate(e, pid, pin, rev)
        require(atlas.fresh(e, pid, pin, rev), "index changed")
        return {
            "project": pid,
            "revision": rev,
            "status": "OK",
            "dimensions": 256,
            **report,
        }
    finally:
        e.mapping = False


def mount(app, e, auth, config):
    @app.post("/api/vector-map/{pid}")
    async def vector_map(pid: str, body: MapRequest, r: Request):
        auth.check(r, True)
        config()
        try:
            result = await view(e, pid, body.query.strip())
        except atlas.ERRORS:
            raise HTTPException(409, "Unavailable or changed project") from None
        auth.check(r, True)
        return result

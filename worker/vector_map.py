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
from . import index_versions as versions
from .policy import Strict, require

SAMPLE = 192
NEIGHBORS = 5


class MapRequest(Strict):
    query: str = Field(default="", max_length=240)
    generation: str | None = Field(default=None, pattern="^(original|[a-f0-9]{32})$")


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


def neighborhoods(points):
    """Connected components of mutual top-3 positive neighbors, sample only."""
    adjacency = [
        {n["index"] for n in p["neighbors"][:3] if n["cosine"] > 0} for p in points
    ]
    visited = set()
    for i in range(len(points)):
        if i in visited:
            continue
        members = set()
        todo = [i]
        while todo:
            k = todo.pop()
            if k not in members:
                members.add(k)
                todo.extend(j for j in adjacency[k] if k in adjacency[j])
        visited.update(members)
        if len(members) > 1:
            for k in members:
                points[k]["cluster"] = i + 1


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
    neighborhoods(points[:n])
    explained = min(1, sum(lam for lam, _ in axes) / total) if total > 1e-10 else 0
    return points, round(explained, 5)


def resolve(db, pid, stamp, revision, generation):
    epoch, active = versions.alias(db, pid)
    generation_id = generation or active
    choices = [active]
    t = versions.trial(db, pid)
    if (
        t
        and t["pin"] == stamp
        and t["revision"] == revision
        and t["space"] == versions.space()
        and t["state"] in ("READY", "EVALUATED", "ACTIVE", "ROLLED_BACK")
    ):
        choices.append(t["parent"] if t["state"] == "ACTIVE" else t["id"])
    require(generation_id in choices, "generation unavailable")
    return epoch, active, generation_id, choices, t


def available(db, pid, stamp, revision, generation):
    _, active, selected, _, t = resolve(db, pid, stamp, revision, generation)
    if selected == active:
        query = (
            "SELECT 1 FROM rag_units WHERE project=? AND length(vector)=1024 LIMIT 1"
        )
    elif selected == t["parent"]:
        query = "SELECT 1 FROM atlas_variant WHERE project=? AND length(original)=1024 LIMIT 1"
    else:
        query = "SELECT 1 FROM atlas_variant WHERE project=? AND length(proposal)=1024 LIMIT 1"
    return db.execute(query, (pid,)).fetchone() is not None


def snapshot(root, pid, stamp, revision, query, generation=None):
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
        epoch, active, generation_id, choices, t = resolve(
            db, pid, stamp, revision, generation
        )
        source = "rag_units"
        if generation_id != active:
            require(
                versions.checksum(db, pid, t, complete=True)
                == (t["baseline"], t["candidate"]),
                "trial changed",
            )
            column = "original" if generation_id == t["parent"] else "proposal"
            source = f"""(SELECT u.project,u.path,u.seq,u.kind,u.symbol,u.line,u.last,v.{column} AS vector
                        FROM rag_units u JOIN atlas_variant v USING(project,path,seq,digest))"""
        total, encoded = db.execute(
            f"""SELECT count(*),count(*) FILTER(WHERE length(vector)=1024)
              FROM {source} WHERE project=?""",
            (pid,),
        ).fetchone()
        count = min(SAMPLE, encoded)
        positions = {int((i + 0.5) * encoded / count) for i in range(count)}
        sample = []
        nearest = []
        for i, row in enumerate(
            db.execute(
                f"""SELECT path,kind,symbol,line,last AS end_line,vector FROM {source}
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
        "generation": generation_id,
        "active": active,
        "choices": choices,
        "epoch": epoch,
        "total": total,
        "encoded": encoded,
        "points": points,
        "explained": explained,
    }


async def view(e, pid, query, generation=None):
    require(not getattr(e, "mapping", False), "map busy")
    e.mapping = True
    try:
        if not e.cfg.agent_rag or not memory.embedding_profiles.compatible(e):
            return {"status": "DISABLED"}
        from . import folder_index

        public = pid
        folder_index.key(pid)
        if folder_index.available(e, pid):
            pid = folder_index.key(pid)
        pin, _, git, _ = folder_index.source(e, pid, False)
        rev = await memory.bounded_read(memory.head, git)
        if not atlas.fresh(e, pid, pin, rev):
            return {"status": "PENDING"}
        epoch = atlas.epoch(e, pid)
        vector = None
        cached = False
        if query:
            require(memory.safe(query), "unsafe query")
            if (
                not local_order.enabled(e)
                or not local_order.present()
                or e.options()["paused"]
            ):
                return {"status": "OFFLINE"}
            await atlas.validate(e, pid, pin, rev)
            require(epoch == atlas.epoch(e, pid), "index switched")
            if not available(e.db, pid, atlas.fingerprint(pin), rev, generation):
                return {"status": "PENDING"}
            try:
                async with asyncio.timeout(18):
                    (blob,), cached = await memory.cached_embed(
                        e, pid, pin, rev, query, [], scope="panel"
                    )
                vector = memory.unpack(blob)
            except atlas.ERRORS:
                return {"status": "OFFLINE"}
        report = await memory.bounded_read(
            snapshot, e.root, pid, atlas.fingerprint(pin), rev, vector, generation
        )
        await atlas.validate(e, pid, pin, rev)
        require(
            epoch == report["epoch"] == atlas.epoch(e, pid)
            and memory.embedding_profiles.compatible(e)
            and atlas.fresh(e, pid, pin, rev),
            "index changed",
        )
        return {
            "project": public,
            "revision": rev,
            "status": "OK",
            "dimensions": 256,
            "mode": ("CACHE" if cached else "NPU") if query else "STORED",
            **report,
        }
    finally:
        e.mapping = False


def mount(app, e, auth, config):
    @app.post("/api/vector-map/{pid}")
    async def vector_map(pid: str, body: MapRequest, r: Request):
        auth.check(r, True)
        config()
        started = time.monotonic()
        try:
            result = await view(e, pid, body.query.strip(), body.generation)
        except atlas.ERRORS:
            raise HTTPException(409, "Unavailable or changed project") from None
        auth.check(r, True)
        if (
            body.query.strip()
            and result["status"] == "OK"
            and result["generation"] == result["active"]
        ):
            from . import query_stats

            query_stats.record(
                e,
                pid,
                "map",
                "search",
                body.query,
                {
                    "mode": result.get("mode", "NPU"),
                    "untrusted_matches": result["points"][-1]["neighbors"]
                    if result.get("points")
                    else [],
                },
                started,
            )
        return result

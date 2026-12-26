"""Bounded local retrieval. Only hashes and embeddings persist, never search text."""

import asyncio
import base64
import hashlib
import json
import math
import re
import sqlite3
import struct
import time
from pathlib import PurePosixPath
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import context, file_view, git_safe, local_order, profiles, registry
from .events import public
from .local_encoder import LIMIT, REVISION
from .policy import SENSITIVE_PATTERN, Strict, require

Kind = Literal["search", "context", "related", "decisions", "similar_issues", "skills"]
VERSION = "memory-v1:256:" + REVISION
DOCS = {".md", ".rst", ".txt"}
CODE = {
    ".py",
    ".rs",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".gd",
    ".cs",
    ".go",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".java",
    ".kt",
    ".sh",
}
SYMBOL = re.compile(
    r"^(?:(?:pub|export|default|async|public|private|static)\s+)*(?:def|class|function|fn|func|struct|interface|enum|trait|type|const)\s+([\w$]+)"
)
MAX_ROWS = 1024
BATCH = 24
TICK = 120


class Search(Strict):
    query: str = Field(min_length=1, max_length=240)
    action: Kind = "search"
    semantic: bool = True
    agent: Literal["codex", "kimi"] = "codex"
    limit: int = Field(default=8, ge=1, le=20)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def safe(text):
    return bool(
        text
        and text.isprintable()
        and public(text, 1024) == text
        and not SENSITIVE_PATTERN.search(text.encode())
    )


def item(kind, text, **kwargs):
    return {"kind": kind, "text": " ".join(text.split())[:220], **kwargs}


def describe(name, blob, rev, query=""):
    preview = file_view.text_preview(blob, rev)
    if preview["status"] != "TEXT":
        return []
    path = PurePosixPath(name)
    if path.suffix.lower() not in DOCS:
        symbols = []
        for i, line in enumerate(preview["content"].splitlines(), 1):
            m = SYMBOL.match(line.strip())
            if m:
                symbols.append((i, m[1][:64]))
        if query:
            symbols.sort(key=lambda pair: query.casefold() not in pair[1].casefold())
        symbols = symbols[:12]
        return [
            item(
                "code",
                path.name + " " + " ".join(s[1] for s in symbols[n : n + 4]),
                path=name,
                line=symbols[n][0] if symbols else 1,
            )
            for n in range(0, max(1, len(symbols)), 4)
        ]
    results = []
    decision = bool(re.search("decision|/adr/|^adr/|решени", name, re.IGNORECASE))
    for i, line in enumerate(preview["content"].splitlines(), 1):
        content = line.strip(" #\t")
        if (
            len(content) < 4
            or line.lstrip().startswith(("```", "<", "|", "!["))
            or not safe(content[:220])
        ):
            continue
        results.append(
            item("decision" if decision else "doc", content, path=name, line=i)
        )
        if len(results) >= 10 and (not query or query.casefold() in content.casefold()):
            break
    if query:
        results.sort(key=lambda row: query.casefold() not in row["text"].casefold())
    return results[:10]


def head(git):
    rev = git.git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    require(git_safe.HASH.fullmatch(rev), "invalid revision")
    return rev


def repository(git, exclude, game, knowledge, query=""):
    rev = head(git)
    candidates = []
    for name, oid, size in file_view.entries(git, exclude, game, rev):
        p = PurePosixPath(name)
        if (
            len(name) > 220
            or not safe(name)
            or not 0 < size <= file_view.PREVIEW
            or any(
                x.startswith(".") or x in ("node_modules", "target", "dist", "vendor")
                for x in p.parts
            )
            or p.suffix.lower() not in CODE | DOCS
        ):
            continue
        require(git_safe.HASH.fullmatch(oid), "invalid blob")
        candidates.append((name, oid, size))
    candidates.sort(
        key=lambda x: (
            bool(query) and query.casefold() not in x[0].casefold(),
            x[0] not in knowledge,
            PurePosixPath(x[0]).suffix.lower() not in DOCS,
            x[0],
        )
    )
    batch = []
    size = 0
    for entry in candidates:
        if len(batch) >= 256 or size + entry[2] > 4 * 1024**2:
            break
        batch.append(entry)
        size += entry[2]
    rows = []
    if batch:
        raw = git.git(
            "cat-file",
            "--batch",
            data=b"".join(oid.encode() + b"\n" for _, oid, _ in batch),
            limit=size + 128 * len(batch),
        )
        pos = 0
        for name, oid, n in batch:
            header = f"{oid} blob {n}\n".encode()
            require(raw.startswith(header, pos), "invalid batch")
            pos += len(header)
            require(raw[pos + n : pos + n + 1] == b"\n", "invalid blob")
            rows.extend(describe(name, raw[pos : pos + n], rev, query))
            pos += n + 1
        require(pos == len(raw), "invalid batch")
    # Only commit subjects, no identities, trailers or patches.
    log = git.git("log", "-32", "--format=%H%x00%s", "--no-show-signature", rev, "--")
    for line in log.decode("utf8", "replace").splitlines():
        commit, _, subject = line.partition("\0")
        if git_safe.HASH.fullmatch(commit) and safe(subject):
            rows.append(item("commit", subject, commit=commit))
    return rev, rows, len(batch) < len(candidates)


def scope(e, pid, client):
    p, g = file_view.project_git(e, pid)
    version, profile = profiles.stored(e, pid)
    require(profile.lifecycle_stage not in ("ARCHIVED", "PAUSED"), "inactive project")
    if client:
        require(
            registry.current(e) == pid
            and e.providers.data_allowed({"project": pid}, "codex", client=True),
            "client denied",
        )
    root = p.root
    identity = root.stat()
    pin = (
        version,
        str(root),
        identity.st_dev,
        identity.st_ino,
        tuple(p.exclude),
        p.identity,
        g.repo,
        local_order.enabled(e),
    )
    return pin, profile, g, pid == "vehicledemo" or root.name.casefold() == "vehicledemo"


def observations(e, pid, p, client):
    rows = []
    for rec in e.db.execute(
        """SELECT id,json_extract(body,'$.title'),json_extract(body,'$.owner')
        FROM cards WHERE project=? AND json_extract(body,'$.source') IN ('manual','progress')
        AND job_id IS NULL ORDER BY rowid DESC LIMIT 96""",
        (pid,),
    ):
        key, title, owner = rec
        if safe(title) and (not client or owner in ("unassigned", "codex", "auto")):
            rows.append(item("card", title, task=key))
    for (body,) in e.db.execute(
        "SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 96", (pid,)
    ):
        job = json.loads(body)
        if (
            job.get("cleaned")
            or job.get("order_digest")
            or job.get("triage")
            or job.get("advisory")
        ):
            continue
        if client:
            try:
                if job.get("local_only") or not e.providers.data_allowed(
                    job, "codex", client=True
                ):
                    continue
            except (ValueError, KeyError, OSError, RuntimeError):
                continue
        title = job.get("task", "").split("\n")[0]
        if not safe(title):
            continue
        failed = job["status"] == "FAILED"
        reason = job.get("reason") or ""
        if failed and re.fullmatch("[a-zA-Z0-9_]{1,60}", reason):
            title = reason + " · " + title
        rows.append(
            item(
                "issue" if failed else "task",
                title,
                task=job["task_id"],
                status=job["status"],
            )
        )
    try:
        catalog = context.skill_catalog(e, p)
    except (ValueError, OSError, RuntimeError, KeyError):
        return rows
    for agent in ("shared", "codex", "kimi"):
        if agent == "kimi" and (client or not p.kimi_enabled):
            continue
        for name in catalog[agent]:
            if name in profiles.GLOBAL:
                continue
            f = context.catalog_path(e, p, agent, name)
            if safe(name):
                rows.append(
                    item(
                        "skill",
                        name + " " + f.read_text().splitlines()[2][12:],
                        scope=agent,
                        skill=name,
                    )
                )
    return rows


def text_for(row):
    return " ".join((row.get("path", "") + " " + row["text"]).split())[:320]


def lexical(query, rows):
    # FTS is ephemeral and scoped to this request, including the tokenizer.
    tokens = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))[:12]
    hits = {}
    if tokens:
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE VIRTUAL TABLE idx USING fts5(text)")
            db.executemany(
                "INSERT INTO idx(rowid,text) VALUES(?,?)",
                ((i + 1, text_for(r)) for i, r in enumerate(rows)),
            )
            expr = " OR ".join('"' + s + '"*' for s in tokens)
            for n, (rid,) in enumerate(
                db.execute(
                    "SELECT rowid FROM idx WHERE idx MATCH ? ORDER BY rank LIMIT 100",
                    (expr,),
                )
            ):
                hits[rid - 1] = 1 / (1 + n / 10)
        except sqlite3.OperationalError:
            # SQLite builds without FTS5 still support exact substring matches.
            pass
        finally:
            db.close()
    for i, row in enumerate(rows):
        if query.casefold() in text_for(row).casefold():
            hits[i] = 2 + hits.get(i, 0)
    return hits


def unpack(blob):
    require(type(blob) is bytes and len(blob) == 1024, "invalid vector")
    v = struct.unpack("<256f", blob)
    require(abs(math.hypot(*v) - 1) < 1e-4, "invalid norm")
    return v


async def embed(inputs):
    result = await local_order.exchange({"op": "memory-v1", "inputs": inputs})
    require(
        isinstance(result, dict)
        and set(result) == {"revision", "vectors", "peak"}
        and result["revision"] == REVISION
        and type(result["peak"]) is int
        and 0 < result["peak"] <= LIMIT
        and isinstance(result["vectors"], list)
        and len(result["vectors"]) == len(inputs),
        "bad embeddings",
    )
    out = []
    for encoded in result["vectors"]:
        require(isinstance(encoded, str) and len(encoded) == 1368, "invalid embedding")
        blob = base64.b64decode(encoded, validate=True)
        unpack(blob)
        out.append(blob)
    return out


def allowed(row, req):
    if row["kind"] == "skill" and row["scope"] not in (req.agent, "shared"):
        return False
    return row["kind"] in {
        "decisions": {"decision"},
        "similar_issues": {"issue"},
        "skills": {"skill"},
    }.get(req.action, {row["kind"]})


async def search(e, pid, req, *, client=False, background=False):
    query = req.query.strip()
    require(safe(query) and (not client or req.agent == "codex"), "unsafe query")
    busy = getattr(e, "memory_busy", set())
    require(len(busy) < 2 and pid not in busy, "memory busy")
    e.memory_busy = busy
    busy.add(pid)
    try:
        return await retrieve(e, pid, req, query, client, background)
    finally:
        busy.discard(pid)


async def retrieve(e, pid, req, query, client, background):
    pin, p, git, game = scope(e, pid, client)
    rev, docs, truncated = await asyncio.to_thread(
        repository, git, pin[4], game, set(p.knowledge), "" if background else query
    )
    if client:
        docs = [r for r in docs if r["kind"] != "commit"]
    records = observations(e, pid, p, client)
    corpus = records + docs
    if not background:
        corpus.sort(key=lambda r: query.casefold() not in text_for(r).casefold())
    rows = [r for r in corpus[:MAX_ROWS] if allowed(r, req) and safe(r["text"])]
    hits = {} if background else await asyncio.to_thread(lexical, query, rows)
    keys = [sha(VERSION + text_for(row)) for row in rows]
    stored = {}
    for key, blob in e.db.execute(
        "SELECT digest,vector FROM memory_vectors WHERE project=? AND digest IN (SELECT value FROM json_each(?))",
        (pid, json.dumps(keys)),
    ):
        try:
            unpack(blob)
        except ValueError:
            continue
        stored[key] = blob
    additions = {}
    state = "TEXT"
    scores = {}
    if req.semantic and local_order.enabled(e):
        state = "BUSY" if local_order.NPU.locked() else "OFFLINE"
        if state != "BUSY" and local_order.present() and not e.options()["paused"]:
            order = sorted(range(len(rows)), key=lambda i: -hits.get(i, 0))
            missing = {}
            for i in order:
                if keys[i] not in stored:
                    missing.setdefault(keys[i], text_for(rows[i]))
                    if len(missing) == BATCH:
                        break
            inputs = [{"text": t, "task": "document"} for t in missing.values()]
            if not background:
                inputs.insert(0, {"text": query, "task": "query"})
            if inputs:
                try:
                    async with asyncio.timeout(30):
                        vectors = await embed(inputs)
                    if not background:
                        q = unpack(vectors.pop(0))
                    additions = dict(zip(missing, vectors, strict=True))
                    stored.update(additions)
                    state = "NPU"
                except (ValueError, TypeError, TimeoutError, OSError, RecursionError):
                    state = "OFFLINE"
            if state == "NPU" and not background:
                scores = {
                    i: math.sumprod(q, unpack(stored[k]))
                    for i, k in enumerate(keys)
                    if k in stored
                }
    # Re-check all sources after the slow boundary. Never return a stale match.
    current, _, other, _ = scope(e, pid, client)
    require(
        current == pin and await asyncio.to_thread(head, other) == rev, "stale revision"
    )
    if getattr(e, "live_memory_config", False):
        from .policy import load

        fresh = load()
        require(fresh.model_dump() == e.cfg.model_dump(), "configuration changed")
    current, profile, _, _ = scope(e, pid, client)
    require(
        current == pin and records == observations(e, pid, profile, client),
        "stale memory",
    )
    if req.semantic and local_order.enabled(e):
        with e.transaction():
            keep = sorted({sha(VERSION + text_for(row)) for row in corpus[:MAX_ROWS]})
            e.db.execute(
                "DELETE FROM memory_vectors WHERE project=? AND digest NOT IN (SELECT value FROM json_each(?))",
                (pid, json.dumps(keep)),
            )
            e.db.executemany(
                "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?)",
                ((pid, k, v) for k, v in additions.items()),
            )
            if not client:
                done = background and set(keys) <= stored.keys()
                stamp = stamp_for(pin, records) if done else ""
                e.db.execute(
                    "INSERT OR REPLACE INTO memory_scans VALUES(?,?,?,?)",
                    (pid, rev, time.time(), stamp),
                )
    rank = sorted(
        (i for i in range(len(rows)) if i in hits or scores.get(i, -1) >= 0.35),
        key=lambda i: -(hits.get(i, 0) + max(0, scores.get(i, 0))),
    )
    if req.action == "related":
        rank = [i for i in rank if rows[i]["text"].casefold() != query.casefold()]
    if req.action == "context":
        # Mix source types before adding more results of the same kind.
        first = {}
        for i in rank:
            first.setdefault(rows[i]["kind"], i)
        rank = list(dict.fromkeys([*first.values(), *rank]))
    result = []
    for i in rank[: req.limit]:
        result.append(
            dict(
                rows[i],
                match="both"
                if i in hits and i in scores and scores[i] >= 0.35
                else "text"
                if i in hits
                else "semantic",
            )
        )
    return {
        "project": pid,
        "revision": rev,
        "knowledge_stale": bool(p.knowledge and rev != p.verified_revision),
        "mode": state,
        "indexed": sum(k in stored for k in keys),
        "total": len(rows),
        "limited": truncated or len(corpus) > MAX_ROWS,
        "untrusted_matches": result,
    }


def stamp_for(pin, records):
    return sha(VERSION + repr(pin) + json.dumps(records, sort_keys=True))


async def advance(e):
    if getattr(e, "live_memory_config", False):
        from .policy import load

        fresh = load()
        require(fresh.state == e.root, "state changed")
        e.cfg = fresh
    for (project,) in e.db.execute(
        "SELECT project FROM memory_scans UNION SELECT project FROM memory_vectors"
    ).fetchall():
        if not registry.permit(e, project) or e.archived(project):
            e.db.execute("DELETE FROM memory_vectors WHERE project=?", (project,))
            e.db.execute("DELETE FROM memory_scans WHERE project=?", (project,))
    if (
        not local_order.enabled(e)
        or local_order.NPU.locked()
        or not local_order.present()
        or e.options()["paused"]
    ):
        return
    row = e.db.execute(
        "SELECT project,revision,stamp FROM memory_scans ORDER BY at LIMIT 1"
    ).fetchone()
    if not row:
        return
    pid, rev, stamp = row
    e.db.execute("UPDATE memory_scans SET at=? WHERE project=?", (time.time(), pid))
    if stamp:
        pin, p, git, _ = scope(e, pid, False)
        if (
            stamp == stamp_for(pin, observations(e, pid, p, False))
            and await asyncio.to_thread(head, git) == rev
        ):
            return
    await search(e, pid, Search(query="index"), background=True)


async def monitor(e):
    while True:
        await asyncio.sleep(TICK * (5 if local_order.battery() else 1))
        try:
            await advance(e)
        except Exception:  # noqa: BLE001, S112 - optional index cannot stop the queue
            continue


def mount(app, e, auth, config):
    @app.post("/api/memory/{pid}")
    async def lookup(pid: str, body: Search, r: Request):
        auth.check(r, True)
        config()
        try:
            task = asyncio.create_task(search(e, pid, body))
            try:
                while not task.done():
                    await asyncio.wait([task], timeout=0.4)
                    if await r.is_disconnected():
                        raise HTTPException(409, "Disconnected")
                result = task.result()
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            auth.check(r, True)
            return result
        except (ValueError, OSError, KeyError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Unavailable or changed project") from None

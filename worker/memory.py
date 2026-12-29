"""Bounded local retrieval. Only hashes and embeddings persist, never search text."""

import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import time
from itertools import islice
from pathlib import PurePosixPath
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field, StrictBool

from . import (
    catalogs,
    context,
    embedding_profiles,
    file_view,
    folder_index,
    git_safe,
    lab_workloads,
    local_order,
    profiles,
    registry,
    retrieval,
    semantic_backends,
    semantic_cache,
)
from . import memory_sources as sources
from .events import public
from .lab_fusion import contribution as contribution  # noqa: PLC0414
from .lab_fusion import fusion_rank as fusion_rank  # noqa: PLC0414
from .local_encoder import REVISION
from .memory_terms import DESCRIPTIONS, passages, terms
from .policy import SENSITIVE_PATTERN, Strict, require

Kind = Literal["search", "context", "related", "decisions", "similar_issues", "skills"]
VERSION = "memory-v3:256:" + REVISION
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
    explain: StrictBool = False
    embedding_profile: str | None = Field(default=None, max_length=48)
    working: bool = False
    generate: StrictBool = False
    auto_answer: StrictBool = False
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


def describe(name, blob, rev, query="", *, excerpts=True):
    preview = file_view.text_preview(blob, rev)
    if preview["status"] != "TEXT":
        return []
    path = PurePosixPath(name)
    structured = path.suffix.lower() in sources.FORMATS
    obj = None
    if structured:
        if not excerpts:
            return []
        document = sources.parse_document(path.suffix.lower(), preview["content"])
        if document is None:
            return []
        obj, fields = document
    lines = preview["content"].splitlines()
    decision = bool(re.search("decision|/adr/|^adr/|решени", name, re.IGNORECASE))
    kind = (
        ("decision" if decision else "doc") if path.suffix.lower() in DOCS else "code"
    )
    selected = []
    if query and excerpts:
        parsed = terms(query)
        if parsed.inventory:
            selected.extend(retrieval.inventory(name, lines, parsed, obj))
        elif path.suffix.lower() == ".md":
            selected.extend(sources.table(name, lines, query))
        for _, line, snippet, fact in passages(lines, query, parsed):
            if safe(snippet):
                row = item(kind, snippet, path=name, line=line)
                row.update(fact)
                selected.append(row)
    # MCP remains limited to its existing projection of symbols and headings.
    if excerpts:
        windows = chunks(lines, kind, name)
        if structured and fields:
            # Give separately labelled records their own stable origin, even
            # when the file is short enough to fit in a single text window.
            for n, line in enumerate(lines, 1):
                if len(windows) >= 32:
                    break
                record = " ".join(line.split())
                if (
                    any(k in record for k in fields)
                    and safe(record)
                    and len(record) <= 220
                ):
                    windows.append(item(kind, record, path=name, line=n, end_line=n))
        seen = {(r["line"], r["text"]) for r in selected}
        documents = selected + [
            row for row in windows if (row["line"], row["text"]) not in seen
        ]
        if path.suffix.lower() == ".md":
            retrieval.sections(documents, lines)
        if structured and query:
            sources.bind(documents, fields)
        return documents
    if path.suffix.lower() not in DOCS:
        symbols = []
        for i, line in enumerate(lines, 1):
            m = SYMBOL.match(line.strip())
            if m:
                symbols.append((i, m[1][:64]))
        if query:
            symbols.sort(key=lambda pair: query.casefold() not in pair[1].casefold())
        symbols = symbols[:12]
        return selected + [
            item(
                "code",
                path.name + " " + " ".join(s[1] for s in symbols[n : n + 4]),
                path=name,
                line=symbols[n][0] if symbols else 1,
            )
            for n in range(0, max(1, len(symbols)), 4)
        ]
    results = []
    seen = {r["line"] for r in selected}
    for i, line in enumerate(lines, 1):
        content = line.strip(" #\t")
        if (
            i in seen
            or len(content) < 4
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
    return (selected + results)[:10]


def chunks(lines, kind, name):
    """Stable line-aware windows, independent of the question or its language."""
    samples = []
    start = end = 0
    buf = ""

    def flush():
        if buf and len(buf) >= 3 and safe(buf):
            samples.append(item(kind, buf, path=name, line=start, end_line=end))

    for number, line in enumerate(lines, 1):
        content = " ".join(line.split())
        if not content or content.startswith(("<", "![", "```")):
            continue
        boundary = content.startswith("#") if kind != "code" else SYMBOL.match(content)
        if buf and (
            boundary or len(buf) + len(content) + 1 > 220 or number - start >= 10
        ):
            flush()
            buf = ""
        # Split long lines without dropping their tail. The exact-match overlay
        # can still select any position, including a seam between two windows.
        while len(content) > 220:
            cut = content.rfind(" ", 100, 221)
            cut = 220 if cut < 0 else cut
            start = end = number
            buf = content[:cut]
            flush()
            buf = ""
            content = content[cut:].lstrip()
        if not buf:
            start = number
        end = number
        buf = (buf + " " + content).strip()
    flush()
    if len(samples) <= 12:
        return samples
    selected = [samples[round(i * (len(samples) - 1) / 11)] for i in range(12)]
    selected[0]["_sampled"] = True
    return selected


def balanced(rows, limit):
    """Do not let the first long file evict other files."""
    counts = {}

    def depth(row):
        path = row.get("path")
        if not path:
            return 0
        n = counts.get(path, 0)
        counts[path] = n + 1
        return n

    return sorted(rows, key=depth)[:limit] if len(rows) > limit else rows


def head(git):
    if isinstance(git, folder_index.Snapshot):
        return git.head()
    rev = git.git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    require(git_safe.HASH.fullmatch(rev), "invalid revision")
    return rev


def working_file(root, name, budget):
    # The name originates in filtered HEAD, never in the request. Pin each
    # component and refuse hard links, non-regular files and oversized reads.
    with os.fdopen(git_safe.open_path(root / name), "rb") as f:
        info = os.fstat(f.fileno())
        require(
            info.st_uid == os.getuid()
            and info.st_nlink == 1
            and 0 < info.st_size <= min(budget, file_view.PREVIEW),
            "unsafe working file",
        )
        data = f.read(info.st_size)
        require(
            len(data) == info.st_size
            and os.fstat(f.fileno()).st_ctime_ns == info.st_ctime_ns,
            "file changed",
        )
        return data


def working_docs(git, candidates, rev, query):
    rows, fingerprints = [], {}
    left = 4 * 1024**2
    for name, _, _ in candidates[:256]:
        try:
            data = working_file(git.repo.root, name, left)
        except (OSError, ValueError):
            continue
        left -= len(data)
        fingerprints[name] = hashlib.sha256(data).hexdigest()
        entries = describe(name, data, rev, query)
        if entries:
            lines = data.decode().splitlines()
            for row in entries:
                number = row["line"]
                row["excerpt"] = "\n".join(
                    f"{i}  {v[:320]}"
                    for i, v in enumerate(
                        lines[max(0, number - 2) : number + 2], max(1, number - 1)
                    )
                    if safe(" ".join(v.split())[:320])
                )
            rows.extend(entries)
    return rows, fingerprints


def tracked(git):
    names = set()
    for rec in git.git("ls-files", "--stage", "-z").split(b"\0"):
        meta, sep, path = rec.partition(b"\t")
        if sep and meta.startswith((b"100644 ", b"100755 ")) and meta.endswith(b" 0"):
            names.add(path)
    return names


def check_working(git, files):
    root = git.repo.root
    present = tracked(git)
    require(all(name.encode() in present for name in files), "stale working index")
    for name, digest in files.items():
        data = working_file(root, name, file_view.PREVIEW)
        require(hashlib.sha256(data).hexdigest() == digest, "stale working file")


def repository(
    git, exclude, game, knowledge, query="", working=False, client=False, priority=()
):
    rev = head(git)
    candidates = []
    types = CODE | DOCS if client else CODE | DOCS | sources.FORMATS
    folder = isinstance(git, folder_index.Snapshot)
    if folder:
        require(not client, "local only")
        working = False
    for name, oid, size in (
        git.entries() if folder else file_view.entries(git, exclude, game, rev)
    ):
        p = PurePosixPath(name)
        if (
            len(name) > 220
            or not safe(name)
            or (not working and not 0 < size <= file_view.PREVIEW)
            or not folder
            and any(
                x.startswith(".") or x in ("node_modules", "target", "dist", "vendor")
                for x in p.parts
            )
            or p.suffix.lower() not in types
            or (
                p.suffix.lower() in sources.FORMATS
                and (
                    sources.PRIVATE.search(name)
                    or p.name.lower()
                    in {
                        "package-lock.json",
                        "composer.lock",
                        "settings.json",
                        "auth.json",
                    }
                )
            )
        ):
            continue
        require(git_safe.HASH.fullmatch(oid), "invalid blob")
        candidates.append((name, oid, size))
    changed = set()
    parsed = terms(query)
    if working:
        present = tracked(git)
        candidates = [x for x in candidates if x[0].encode() in present]
        patterns = ["*" + ext for ext in sorted(types)]
        changed = set(git.git("ls-files", "-m", "-z", "--", *patterns).split(b"\0"))
        changed.update(
            git.git(
                "diff-index", "--cached", "--name-only", "-z", rev, "--", *patterns
            ).split(b"\0")
        )
    candidates.sort(
        key=lambda x: (
            bool(query) and query.casefold() not in x[0].casefold(),
            -parsed.coverage(x[0]),
            x[0].encode() not in changed,
            not (
                (parsed.metric or parsed.question)
                and re.search(
                    "power|engine|motor|profiles?|specs?|config|settings",
                    x[0],
                    re.IGNORECASE,
                )
            ),
            x[0] not in priority,
            x[0] not in knowledge,
            PurePosixPath(x[0]).suffix.lower() not in DOCS | sources.FORMATS,
            x[0],
        )
    )
    if working:
        rows, files = working_docs(git, candidates, rev, query)
        return rev, rows, len(files) < len(candidates), files
    batch = []
    size = 0
    for entry in candidates:
        if len(batch) >= 256 or size + entry[2] > 4 * 1024**2:
            break
        batch.append(entry)
        size += entry[2]
    rows = []
    if folder:
        for name, oid, n in batch:
            rows.extend(
                r | {"local_digest": oid}
                for r in describe(name, git.read(name, oid, n), rev, query)
            )
        return rev, rows, bool(git.skipped or len(batch) < len(candidates)), {}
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
            rows.extend(
                describe(name, raw[pos : pos + n], rev, query, excerpts=not client)
            )
            pos += n + 1
        require(pos == len(raw), "invalid batch")
    # Only commit subjects, no identities, trailers or patches.
    log = git.git("log", "-32", "--format=%H%x00%s", "--no-show-signature", rev, "--")
    for line in log.decode("utf8", "replace").splitlines():
        commit, _, subject = line.partition("\0")
        if git_safe.HASH.fullmatch(commit) and safe(subject):
            rows.append(item("commit", subject, commit=commit))
    return rev, rows, len(batch) < len(candidates), {}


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
    return rows + skill_observations(e, p, client)


def skill_observations(e, p, client, *, index=None):
    rows = []
    try:
        index = index or context.catalog(e, p)
    except (ValueError, OSError, RuntimeError, KeyError):
        return rows
    for agent in ("shared", "codex", "kimi"):
        if agent == "kimi" and (client or not p.kimi_enabled):
            continue
        for name, entry in index.entries.items():
            if entry.scope == agent and safe(name):
                rows.append(
                    item(
                        "skill", name + " " + entry.description, scope=agent, skill=name
                    )
                )
    return rows


def text_for(row):
    return " ".join(
        (
            row.get("path", "")[-72:]
            + " "
            + row.get("section", "")[:64]
            + " "
            + row["text"]
        ).split()
    )[:320]


def relevance(row, query, parsed):
    text = text_for(row)
    return (
        20
        * (
            query.casefold()
            in {
                row.get("path", "").casefold(),
                row.get("path", "").rsplit("/", 1)[-1].casefold(),
            }
        )
        + 24 * bool(row.get("table_row") or row.get("listing"))
        + 4 * bool(row.get("linked"))
        + 10 * ("power" in row or "quantity" in row)
        + 1.5 * ("_facets" in row)
        + 3 * (query.casefold() in text.casefold())
        + parsed.coverage(text) / max(1, len(parsed.groups))
    )


def lexical(query, rows):
    parsed = terms(query)
    # FTS is ephemeral and scoped to this request, including the tokenizer.
    tokens = [word for group in parsed.groups for word in group] or list(
        dict.fromkeys(re.findall(r"\w+", query.casefold()))
    )[:12]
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
        bonus = relevance(row, query, parsed)
        if bonus:
            hits[i] = bonus + hits.get(i, 0)
    return hits


def unpack(blob):
    require(type(blob) is bytes and len(blob) == 1024, "invalid vector")
    v = struct.unpack("<256f", blob)
    require(abs(math.hypot(*v) - 1) < 1e-4, "invalid norm")
    return v


async def embed(inputs):
    return await semantic_backends.ENCODER.embed_batch(
        inputs, space=embedding_profiles.SPACE
    )


async def pre_dispatch(e, pid, pin, rev, client):
    current, _, git, _ = folder_index.source(e, pid, client)
    require(current == pin and await bounded_read(head, git) == rev, "stale revision")
    if getattr(e, "live_memory_config", False):
        from .policy import load

        require(load().model_dump() == e.cfg.model_dump(), "policy changed")
    require(
        embedding_profiles.compatible(e)
        and folder_index.source(e, pid, client)[0] == pin
        and local_order.enabled(e),
        "scope changed",
    )
    if e.options()["paused"]:
        from .lab_workloads import Busy

        raise Busy()


async def leased_embed(
    e,
    inputs,
    *,
    priority=1,
    scope=None,
    guard=None,
    tally=None,
    before_send=None,
    sliceable=False,
    join_key=None,
):
    from . import semantic_queue

    return await semantic_queue.execute(
        e,
        inputs,
        scope=scope,
        priority=priority,
        guard=guard,
        tally=tally,
        before_send=before_send,
        sliceable=sliceable,
        join_key=join_key,
    )


async def cached_embed(
    e, pid, pin, rev, query, documents, *, scope, profile=None, verify=None
):
    return await semantic_cache.vectors(
        e,
        pid,
        pin,
        rev,
        query,
        documents,
        scope=scope,
        profile=profile or embedding_profiles.CATALOG["generic"],
        verify=verify,
    )


def allowed(row, req):
    if row["kind"] == "skill" and row["scope"] not in (req.agent, "shared"):
        return False
    return row["kind"] in {
        "decisions": {"decision"},
        "similar_issues": {"issue"},
        "skills": {"skill"},
    }.get(req.action, {row["kind"]})


async def bounded_read(func, *args):
    # Cancelling to_thread does not stop the thread. Keep the project's slot
    # until the bounded Git or file operation has actually stopped.
    task = asyncio.create_task(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


async def search(
    e, pid, req, *, client=False, background=False, launcher=False, auto=False
):
    folder_index.key(pid)
    query = req.query.strip()
    require(safe(query) and (not client or req.agent == "codex"), "unsafe query")
    require(
        not (req.generate or req.auto_answer)
        or (not (client or background or req.working) and req.action == "search"),
        "generation is HEAD files only",
    )
    busy = getattr(e, "memory_busy", set())
    e.memory_busy = busy
    scans = getattr(e, "memory_background", {})
    e.memory_background = scans
    if not background and pid in scans:
        # A foreground user should not get a spurious failure every time the
        # background index owns their project. Never race two active readers.
        try:
            async with asyncio.timeout(12):
                await scans[pid].wait()
        except TimeoutError:
            raise ValueError("memory busy") from None
    require(len(busy) < 2 and pid not in busy, "memory busy")
    busy.add(pid)
    if background:
        scans[pid] = asyncio.Event()
    started = time.monotonic()
    try:
        folder = not client and not background and folder_index.available(e, pid)
        namespace = folder_index.key(pid) if folder else pid
        report = await retrieve(
            e, namespace, req, query, client, background, launcher, auto
        )
        if folder:
            report["project"] = pid
            report["source_kind"] = "folder"
        if not background:
            route = report["route"]
            e.emit(
                "MEMORY_SEARCH",
                source="memory",
                payload={
                    "surface": "mcp" if client else "launcher" if launcher else "panel",
                    "mode": report["mode"],
                    "strata": route["strata"],
                    "result": route["result"],
                    "matches": len(report["untrusted_matches"]),
                    "duration_ms": round((time.monotonic() - started) * 1000),
                },
            )
        return report
    finally:
        busy.discard(pid)
        if background:
            scans.pop(pid).set()


def infer_facet(labels, query_vector, vectors):
    # These are similarities, not confidence percentages. Abstain on ties.
    scores = sorted(
        (
            (math.sumprod(query_vector, unpack(v)), k)
            for k, v in zip(labels, vectors, strict=True)
        ),
        reverse=True,
    )
    if not scores:
        return None
    best, kind = scores[0]
    if (
        best < 0.30
        or (len(scores) == 1 and best < 0.37)
        or (len(scores) > 1 and best - scores[1][0] < 0.04)
    ):
        return None
    return kind


def shortlist(rows, hits, question):
    order = sorted(range(len(rows)), key=lambda i: -hits.get(i, 0))
    if not question:
        return order
    # Reserve room for multiple sources in a cold seven-passage batch.
    first = {}
    for i in order:
        first.setdefault(rows[i].get("path", rows[i]["kind"]), i)
    return list(dict.fromkeys([*islice(first.values(), 5), *order]))


async def retrieve(
    e, pid, req, query, client, background, launcher, auto, *, evaluation=None
):
    require(
        not launcher or (not client and not background and req.action == "search"),
        "invalid launcher request",
    )
    pin, p, git, game = folder_index.source(e, pid, client)
    folder = isinstance(git, folder_index.Snapshot)
    if folder:
        require(
            not client
            and not background
            and req.action not in ("skills", "similar_issues"),
            "local files only",
        )
    require(
        not req.working
        or (not client and not background and req.action in ("search", "context")),
        "working copy is UI only",
    )
    parsed = terms(query)
    if evaluation is not None:
        # Private evaluation of HEAD retrieval only. Never read pinned overlays,
        # task history or inventory catalogs, generate answers or persist queries.
        require(
            launcher
            and not (
                auto
                or folder
                or req.working
                or req.generate
                or req.auto_answer
                or parsed.inventory
                or parsed.count
            )
            and req.explain
            and req.semantic
            and req.action == "search",
            "unsupported evaluation",
        )
    profile_choice = embedding_profiles.resolve(
        p, req.action, query, req.embedding_profile
    )
    smart = req.auto_answer and parsed.question
    local_rows = []
    fingerprint = ""
    stale = False

    def read_local():
        return sources.pinned(e.root, git.repo.root, pid, pin[4], game, query)

    if (
        evaluation is None
        and not (client or background or folder)
        and req.action == "search"
        and (
            req.working
            or smart
            or req.generate
            or (req.semantic and parsed.question)
            or (launcher and auto)
        )
    ):
        local_rows, fingerprint, stale = await bounded_read(read_local)
    isolated = bool(local_rows) and not req.working
    wants = (req.generate or smart) and not (isolated or folder)
    catalog = []
    catalog_stamp = ""
    if (
        parsed.inventory
        and req.action == "search"
        and not (client or background or req.working or isolated or folder)
    ):
        rev = await bounded_read(head, git)
        try:
            catalog, catalog_stamp = await bounded_read(
                catalogs.read, e.root, git, pid, pin[4], game, rev, parsed
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RecursionError,
            OSError,
            OverflowError,
        ):
            stale = True
    if catalog:
        docs, truncated, files = catalog, False, {}
    elif isolated:
        rev, docs, truncated, files = (
            await bounded_read(head, git),
            local_rows,
            False,
            {},
        )
    else:
        priority = ()
        if e.cfg.agent_rag and not (background or req.working) and query:
            from . import atlas, briefing

            if atlas.fresh(e, pid, pin, await bounded_read(head, git)):
                candidates = await briefing.candidates_for(
                    e, pid, atlas.keywords(query) - briefing.NOISE
                )
                priority = {r["path"] for r in briefing.rank(candidates, query)[:24]}
        rev, docs, truncated, files = await bounded_read(
            repository,
            git,
            pin[4],
            game,
            set(p.knowledge),
            "" if background else query,
            req.working,
            client,
            priority,
        )
        docs = local_rows + docs
    if client or launcher or wants:
        docs = [r for r in docs if r["kind"] != "commit"]
    records = (
        []
        if req.working or launcher or wants or isolated or folder
        else observations(e, pid, p, client)
    )
    if not (client or background or isolated or catalog):
        sources.links(docs, query)
    corpus = records + docs
    eligible = [r for r in corpus if allowed(r, req) and safe(r["text"])]
    inventory_partial = truncated or stale
    for row in eligible:
        if row.pop("_sampled", False):
            truncated = True
            if row.get("listing"):
                inventory_partial = True
    list_answer = (
        retrieval.listing_answer(
            eligible, req.limit, count=parsed.count, partial=inventory_partial
        )
        if parsed.inventory and req.action == "search" and not (client or background)
        else None
    )
    if catalog and list_answer:
        from collections import Counter

        groups = Counter(row.pop("_group") for row in catalog)
        list_answer["text"] = (
            "Записей в каталогах — "
            + str(len(catalog))
            + " · "
            + " · ".join(f"{key} — {n}" for key, n in groups.items())
        )
        list_answer["count"] = len(catalog)
    for row in eligible:
        row.pop("_label", None)
    counting = parsed.count and req.action == "search" and not (client or background)
    stated = (
        retrieval.stated_counts(eligible, parsed, req.limit)
        if counting and not list_answer
        else None
    )
    if list_answer:
        list_answer["more"] |= inventory_partial
        eligible = [r for r in eligible if r.get("listing")]
    if background:
        rows = balanced(eligible, MAX_ROWS)
    else:
        # Keep direct and structured matches, then spread the semantic budget.
        ranked = sorted(eligible, key=lambda r: -relevance(r, query, parsed))
        front = [r for r in ranked[: MAX_ROWS // 2] if relevance(r, query, parsed) > 0]
        rows = front + balanced(ranked[len(front) :], MAX_ROWS - len(front))
    compatible = embedding_profiles.compatible(e)
    hits = {} if background else await bounded_read(lexical, query, rows)
    keys = [sha(VERSION + text_for(row)) for row in rows]
    stored = {}
    vectors_for_rows = (
        ((k, evaluation.vectors[k]) for k in set(keys) if k in evaluation.vectors)
        if evaluation is not None
        else e.db.execute(
            "SELECT digest,vector FROM memory_vectors WHERE project=? AND digest IN (SELECT value FROM json_each(?))",
            (pid, json.dumps(keys)),
        )
    )
    for key, blob in vectors_for_rows:
        try:
            unpack(blob)
        except ValueError:
            continue
        stored[key] = blob
    if not compatible:
        stored.clear()
    additions = {}
    state = "TEXT"
    scores = {}
    # Enter answers unambiguous fields immediately. For conversational
    # launcher questions without a direct fact, use the local encoder too.
    auto = (
        auto
        and launcher
        and parsed.question
        and not any("power" in r or "quantity" in r for r in rows)
    )
    paired = sources.PAIR.search(query)
    direct = any("power" in r or "quantity" in r for r in rows) and not paired
    question = parsed.question and not (client or background)
    inferred = None
    if (
        compatible
        and not (list_answer or stated)
        and (req.semantic or auto or req.generate or (smart and not direct))
        and local_order.enabled(e)
    ):
        state = (
            "BUSY"
            if local_order.NPU.locked()
            and (background or not getattr(e, "semantic_running", False))
            else "OFFLINE"
        )
        if state != "BUSY" and local_order.present() and not e.options()["paused"]:
            order = shortlist(rows, hits, question)
            facets = list(
                dict.fromkeys(k for i in order for k in rows[i].get("_facets", {}))
            )[:4]
            if facets:
                facets.append("other")
            # Edited excerpts are request-only. Keep the query and its best
            # candidates within one hardware batch instead of re-encoding 24.
            batch_limit = (
                7 if req.working or isolated or (launcher and not wants) else BATCH
            )
            missing = {}
            for i in order:
                if keys[i] not in stored:
                    missing.setdefault(keys[i], text_for(rows[i]))
                    if len(missing) == batch_limit - len(facets):
                        break
            inputs = [{"text": t, "task": "document"} for t in missing.values()]
            inputs.extend({"text": DESCRIPTIONS[k], "task": "document"} for k in facets)
            if not background:
                inputs.insert(0, {"text": query, "task": "query"})
            if inputs:
                try:
                    async with asyncio.timeout(30):
                        if evaluation is not None:
                            vectors = await leased_embed(
                                e,
                                inputs,
                                priority=2,
                                guard=lambda: evaluation.guard(pin, rev),
                            )
                            cached = False
                        elif background or req.working or isolated:
                            vectors = await leased_embed(
                                e,
                                inputs,
                                priority=2 if background else 0,
                                guard=lambda: pre_dispatch(e, pid, pin, rev, client),
                            )
                            cached = False
                        else:
                            vectors, cached = await cached_embed(
                                e,
                                pid,
                                pin,
                                rev,
                                query,
                                inputs[1:],
                                profile=profile_choice,
                                scope="mcp"
                                if client
                                else "launcher"
                                if launcher
                                else "panel",
                            )
                    if not background:
                        q = unpack(vectors.pop(0))
                    if facets:
                        inferred = infer_facet(facets, q, vectors[-len(facets) :])
                        del vectors[-len(facets) :]
                    additions = dict(zip(missing, vectors, strict=True))
                    stored.update(additions)
                    state = "CACHE" if cached else "NPU"
                except lab_workloads.Busy:
                    state = "BUSY"
                except (ValueError, TypeError, TimeoutError, OSError, RecursionError):
                    state = "OFFLINE"
            if state in ("NPU", "CACHE") and not background:
                scores = {
                    i: math.sumprod(q, unpack(stored[k]))
                    for i, k in enumerate(keys)
                    if k in stored
                }
    if scores or additions:
        require(embedding_profiles.compatible(e), "embedding space changed")
    if req.working and not folder:
        await bounded_read(check_working, git, files)
    if catalog:
        require(
            (await bounded_read(catalogs.load, e.root, git.repo.root, pid))[1]
            == catalog_stamp,
            "changed catalog",
        )
    if fingerprint:
        require(
            (await bounded_read(read_local))[1] == fingerprint, "changed local source"
        )
    # Re-check all sources after the slow boundary. Never return a stale match.
    current, _, other, _ = folder_index.source(e, pid, client)
    require(current == pin and await bounded_read(head, other) == rev, "stale revision")
    if getattr(e, "live_memory_config", False):
        from .policy import load

        fresh = load()
        require(fresh.model_dump() == e.cfg.model_dump(), "configuration changed")
    current, profile, _, _ = folder_index.source(e, pid, client)
    require(
        current == pin
        and (
            folder
            or req.working
            or launcher
            or wants
            or isolated
            or records == observations(e, pid, profile, client)
        ),
        "stale memory",
    )
    if (
        compatible
        and embedding_profiles.compatible(e)
        and not folder
        and (not launcher or wants)
        and not (req.working or isolated or list_answer or counting)
        and (req.semantic or wants)
        and local_order.enabled(e)
    ):
        with e.transaction():
            # A narrowed query or client cannot evict other current sources.
            # Only the canonical pass reconciles the complete bounded index.
            if background:
                keep = sorted(set(keys))
                e.db.execute(
                    "DELETE FROM memory_vectors WHERE project=? AND digest NOT IN (SELECT value FROM json_each(?))",
                    (pid, json.dumps(keep)),
                )
            else:
                # A lexical overlay depends on the query and is never part of
                # the durable semantic index. Keep only deterministic windows.
                stable = {
                    keys[i]
                    for i, r in enumerate(rows)
                    if (
                        "end_line" in r
                        and not r.get("table_row")
                        and not r.get("listing")
                    )
                    or "path" not in r
                }
                additions = {k: v for k, v in additions.items() if k in stable}
                free = (
                    2 * MAX_ROWS
                    - e.db.execute(
                        "SELECT COUNT(*) FROM memory_vectors WHERE project=?", (pid,)
                    ).fetchone()[0]
                )
                additions = dict(islice(additions.items(), max(0, free)))
            e.db.executemany(
                "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?)",
                ((pid, k, v) for k, v in additions.items()),
            )
            if background:
                done = set(keys) <= stored.keys()
                stamp = stamp_for(pin, records) if done else ""
                e.db.execute(
                    "INSERT OR REPLACE INTO memory_scans VALUES(?,?,?,?)",
                    (pid, rev, time.time(), stamp),
                )
            elif not client:
                e.db.execute(
                    "INSERT INTO memory_scans VALUES(?,?,?,?) ON CONFLICT(project) DO UPDATE SET stamp='' WHERE memory_scans.revision!=excluded.revision",
                    (pid, rev, time.time(), ""),
                )
    for i, row in enumerate(rows):
        options = row.pop("_facets", {})
        if options:
            # Remove the shortlist-only boost. Suggestions stay distinct from
            # explicit values and are never treated as proof of the intent.
            hits[i] = hits.get(i, 0) - 1.5
            if inferred in options and scores.get(i, 0) >= 0.35:
                row["suggestion"] = options[inferred]

    rank = fusion_rank(rows, hits, scores, question, state)
    # A preference resolves score ties only. Never remove a literal or direct answer.
    if profile_choice.preferred and not (question or counting or list_answer):
        rank.sort(
            key=lambda i: (
                -contribution(
                    rows[i], hits.get(i, 0), scores.get(i, 0), question, state
                ),
                rows[i]["kind"] not in profile_choice.preferred,
            )
        )
    initial = {i: j for j, i in enumerate(rank, 1)} if req.explain else {}
    answering = (
        question
        and req.action == "search"
        and (launcher or req.auto_answer or req.generate or req.working or req.semantic)
    )
    rerank_info = None
    if (answering or counting) and not list_answer:
        rank, rerank_info = semantic_backends.rerank(rows, rank, parsed, scores)
    if req.action == "related":
        rank = [i for i in rank if rows[i]["text"].casefold() != query.casefold()]
    if req.action == "context":
        # Mix source types before adding more results of the same kind.
        first = {}
        for i in rank:
            first.setdefault(rows[i]["kind"], i)
        rank = list(dict.fromkeys([*first.values(), *rank]))
    result = []
    for i in rank:
        if len(result) >= req.limit:
            break
        row = rows[i]
        if counting and any(
            row.get("path")
            and row["path"] == other.get("path")
            and row["line"] == other["line"]
            for other in result
        ):
            continue
        if "path" in row and any(
            row["path"] == other.get("path")
            and (row["text"] in other["text"] or other["text"] in row["text"])
            and other["line"] <= row.get("end_line", row["line"])
            and row["line"] <= other.get("end_line", other["line"])
            and not ("power" in row or "quantity" in row)
            for other in result
        ):
            continue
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
        if req.explain:
            result[-1]["evidence"] = {
                "lexical": hits.get(i),
                "cosine": scores.get(i),
                "fusion": contribution(
                    rows[i], hits.get(i, 0), scores.get(i, 0), question, state
                ),
                "before_evidence": initial.get(i),
                "preferred_kind": row["kind"] in profile_choice.preferred,
            }
    answer = None
    route = {"strata": "SKIPPED", "result": "MATCHES"}
    if folder or isolated or (local_rows and req.working):
        route["result"] = "LOCAL"
    table = [r for r in eligible if r.get("table_row")]
    if list_answer:
        answer = list_answer
    elif counting:
        answer = stated or {"status": "INSUFFICIENT"}
        if answer["status"] == "INSUFFICIENT":
            # Never flood the launcher with incidental UI strings and identifiers.
            result = [
                r
                for r in result
                if PurePosixPath(r.get("path", "")).suffix in DOCS
                and re.search(r"\d", r["text"])
            ][:3]
    elif (
        question
        and req.action == "search"
        and not result
        and (launcher or req.auto_answer or req.generate or req.semantic or req.working)
    ):
        answer = {"status": "INSUFFICIENT"}
    elif table and (smart or req.generate or req.working or req.semantic):
        same_table = len({(r["path"], r["table_id"]) for r in table}) == 1
        labels = {r["text"].split(" · ")[0].casefold() for r in table}
        if same_table and (
            not paired or (len(table) == len(labels) == 2 and sources.focus(query))
        ):
            answer = {
                "status": "EXTRACT",
                "text": " · ".join(r["text"] for r in table[:3]),
                "citations": [
                    {
                        "path": r["path"],
                        "line": r["line"],
                        "end_line": r["line"],
                        "quote": r["text"],
                    }
                    for r in table[:3]
                ],
            }
        else:
            answer = {"status": "INSUFFICIENT"}
    elif wants and (req.generate or not direct):
        from . import rag

        if paired:
            answer = {"status": "INSUFFICIENT"}
        else:
            answer = await rag.generate(
                e, pid, query, result, pin, rev, game, route=route
            )
    if answer:
        route["result"] = answer["status"]
    return {
        **({"answer": answer} if answer else {}),
        **(
            {
                "embedding": {
                    "profile": profile_choice.id,
                    "space": embedding_profiles.SPACE,
                    "model": embedding_profiles.MODEL,
                    "revision": REVISION,
                    "strategy": "hybrid" if scores else "lexical",
                    "reranker": rerank_info,
                    "evidence_rerank": bool(
                        (answering or counting) and not list_answer
                    ),
                }
            }
            if req.explain
            else {}
        ),
        "route": route,
        "local_source": folder or bool(local_rows),
        "local_stale": stale,
        "project": pid,
        "working": req.working,
        "power_query": parsed.power,
        "revision": rev,
        "knowledge_stale": bool(p.knowledge and rev != p.verified_revision),
        "mode": state,
        "indexed": sum(k in stored for k in keys),
        "total": len(rows),
        "limited": truncated or len(corpus) > MAX_ROWS,
        "untrusted_matches": result,
    }


def stamp_for(pin, records):
    return sha(
        VERSION + "sections-v2:" + repr(pin) + json.dumps(records, sort_keys=True)
    )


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
            and await bounded_read(head, git) == rev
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
            from . import query_stats

            started = time.monotonic()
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
            query_stats.record(
                e,
                pid,
                "panel",
                body.action,
                body.query,
                result,
                started,
                local=body.working or bool(result.get("local_source")),
            )
            return result
        except (ValueError, OSError, KeyError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Unavailable or changed project") from None

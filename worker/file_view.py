"""Authenticated text previews of tracked files and changed task results."""

import asyncio
import re
from fnmatch import fnmatchcase

from fastapi import HTTPException, Query, Request, Response

from . import cloud, git_safe, registry, trees
from .policy import SENSITIVE_PATTERN, require
from .store import READY

PAGE = 40
PREVIEW = 64 * 1024
HIDDEN_NAMES = {
    "agents.md",
    "claude.md",
    "skill.md",
    ".panopticat.toml",
    "auth.json",
    "config.toml",
    "settings.json",
}
HIDDEN_PATTERNS = (
    "*.env",
    ".env*",
    "*credential*",
    "*secret*",
    "*token*",
    "*.ovpn",
    "*.p8",
    "*.jks",
    "*.p12",
    "*.log",
    "*.db",
    "*.sqlite*",
)
PROJECT_ID = re.compile(r"[a-zA-Z0-9_-]{1,48}")


def project_git(e, pid):
    require(PROJECT_ID.fullmatch(pid) and not e.archived(pid), "unknown project")
    project = e.project(pid)
    require(registry.verify(e, pid) == project.root, "unknown project")
    return project, git_safe.Git(cloud.layout(project))


def permitted(name, exclude, vehicledemo):
    try:
        trees.pathcheck(name, exclude)
    except ValueError:
        return False
    lowered = name.lower()
    if any(
        part in HIDDEN_NAMES
        or any(fnmatchcase(part, pattern) for pattern in HIDDEN_PATTERNS)
        for part in lowered.split("/")
    ):
        return False
    if SENSITIVE_PATTERN.search(name.encode("utf-8")):
        return False
    if vehicledemo:
        return not any(
            fnmatchcase(lowered, pattern)
            for pattern in ("game/assets/*", "docs/engine/*", "docs/engine_map.md")
        )
    return True


def entries(git, exclude, vehicledemo, revision, path=None):
    command = ("--literal-pathspecs", "ls-tree", "-rlz", "--full-tree", revision)
    if path is not None:
        command += ("--", path)
    for record in git.git(*command).split(b"\0"):
        if not record:
            continue
        meta, name = record.split(b"\t", 1)
        mode, kind, oid, length = meta.decode("ascii").split()
        if mode not in {"100644", "100755"} or kind != "blob":
            continue
        try:
            name = name.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if permitted(name, exclude, vehicledemo):
            yield name, oid, int(length)


def read_snapshot(git, exclude, vehicledemo, query, offset, path, expected):
    revision = git.git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    require(git_safe.HASH.fullmatch(revision), "invalid HEAD")
    if expected is not None and expected != revision:
        return {"revision": revision, "status": "STALE"}
    if path is None:
        rows = []
        matched = 0
        query = query.casefold()
        for name, _, size in entries(git, exclude, vehicledemo, revision):
            if query not in name.casefold():
                continue
            if len(rows) == PAGE:
                return {
                    "revision": revision,
                    "files": rows,
                    "next_offset": offset + PAGE,
                }
            if matched >= offset:
                rows.append({"path": name, "size": size})
            matched += 1
        return {"revision": revision, "files": rows, "next_offset": None}

    if expected != revision:
        return {"revision": revision, "status": "STALE"}
    if not permitted(path, exclude, vehicledemo):
        return {"revision": revision, "status": "UNAVAILABLE"}
    row = next(
        (
            item
            for item in entries(git, exclude, vehicledemo, revision, path)
            if item[0] == path
        ),
        None,
    )
    if row is None:
        return {"revision": revision, "status": "UNAVAILABLE"}
    _, oid, size = row
    if size > PREVIEW:
        return {"revision": revision, "status": "TOO_LARGE", "size": size}
    require(git_safe.HASH.fullmatch(oid), "invalid object")
    raw = git.git("cat-file", "--batch", data=oid.encode() + b"\n", limit=PREVIEW + 128)
    header, _, blob = raw.partition(b"\n")
    require(
        header == f"{oid} blob {size}".encode()
        and len(blob) == size + 1
        and blob.endswith(b"\n"),
        "invalid object",
    )
    return text_preview(blob[:-1], revision)


def text_preview(blob, revision):
    size = len(blob)
    if SENSITIVE_PATTERN.search(blob):
        return {"revision": revision, "status": "UNAVAILABLE"}
    try:
        content = blob.decode("utf-8")
    except UnicodeDecodeError:
        content = None
    if content is None or any(
        not char.isprintable() and char not in "\r\n\t" for char in content
    ):
        return {"revision": revision, "status": "BINARY", "size": size}
    return {"revision": revision, "status": "TEXT", "size": size, "content": content}


def result_snapshot(e, pid, task_id, path, expected):
    require(
        PROJECT_ID.fullmatch(pid) and re.fullmatch(r"[a-f0-9]{32}", task_id),
        "invalid task",
    )
    with e.lock(task_id):
        task = e.task(task_id)
        require(task["project"] == pid and not e.archived(pid), "unknown task")
        project = e.task_project(task)
        require(registry.verify(e, pid) == project.root, "unknown project")
        revision = task.get("result_revision")
        if revision != expected:
            return {"revision": revision, "status": "STALE"}
        if task["status"] not in READY or not permitted(
            path,
            project.exclude,
            pid == "vehicledemo" or project.root.name.casefold() == "vehicledemo",
        ):
            return {"revision": revision, "status": "UNAVAILABLE"}
        base, result = e.data(task)
        prior, current = base.get(path), result.get(path)
        if prior == current:
            return {"revision": revision, "status": "UNAVAILABLE"}
        label = (
            "deleted" if current is None else "created" if prior is None else "modified"
        )
        entry = prior if current is None else current
        if entry[0] not in ("100644", "100755"):
            return {"revision": revision, "status": "UNAVAILABLE"}
        encoded = entry[1]
        size = len(encoded) // 4 * 3 - encoded[-2:].count("=")
        if size > PREVIEW:
            return {
                "revision": revision,
                "status": "TOO_LARGE",
                "size": size,
                "change": label,
            }
        return {**text_preview(trees.raw(entry), revision), "change": label}


def mount(app, e, auth, config):
    folder_slots = asyncio.Semaphore(2)

    @app.get("/api/result-files/{pid}/{task_id}")
    async def result_file(
        pid: str,
        task_id: str,
        request: Request,
        response: Response,
        path: str = Query(min_length=1, max_length=512),
        revision: str = Query(pattern=r"^[a-f0-9]{64}$"),
    ):
        if auth.check(request)["role"] != "control":
            raise HTTPException(403)
        config()
        try:
            data = result_snapshot(e, pid, task_id, path, revision)
        except (ValueError, RuntimeError, OSError):
            raise HTTPException(409, "Task result unavailable") from None
        response.headers["Cache-Control"] = "no-store"
        return data

    @app.get("/api/project-files/{pid}")
    async def files(
        pid: str,
        request: Request,
        response: Response,
        q: str = Query(default="", max_length=160),
        offset: int = Query(default=0, ge=0, le=100_000),
        path: str | None = Query(default=None, max_length=512),
        revision: str | None = Query(default=None, max_length=64),
        decision_profile: int | None = Query(default=None, ge=1),
    ):
        session = auth.check(request)
        if path is not None and session["role"] != "control":
            raise HTTPException(403)
        config()
        try:
            # Resolve the current registration on the event loop. Pure Git
            # reads can then run in a thread without touching the service DB.
            from . import atlas, folder_index, memory

            folder_index.key(pid)

            def check_profile():
                if decision_profile is None:
                    return
                from . import decision_history, profiles

                version, profile = profiles.stored(e, pid)
                require(
                    version == decision_profile
                    and revision
                    and profile.verified_revision == revision
                    and path in profile.knowledge
                    and decision_history.candidate(path),
                    "decision unavailable",
                )

            if folder_index.available(e, pid):
                require(decision_profile is None, "Git required")
                require(
                    session["role"] == "control" and path and revision, "preview only"
                )
                if folder_slots.locked():
                    raise HTTPException(429, "Local preview busy")
                async with folder_slots:
                    pin, _, snap, _ = folder_index.resolve(e, pid)
                    require(
                        await memory.bounded_read(memory.head, snap) == revision
                        and path in snap.files,
                        "stale folder",
                    )
                    data = text_preview(snap.files[path][1], revision)
                    await atlas.validate(e, folder_index.key(pid), pin, revision)
                if auth.check(request)["role"] != "control":
                    raise HTTPException(403)
                response.headers["Cache-Control"] = "no-store"
                return data
            check_profile()
            project, git = project_git(e, pid)
            project = project.model_copy(deep=True)
            data = await asyncio.to_thread(
                read_snapshot,
                git,
                project.exclude,
                pid == "vehicledemo" or git.repo.root.name.casefold() == "vehicledemo",
                q,
                offset,
                path,
                revision,
            )
            if decision_profile is not None and data["status"] == "TEXT":
                tip = (
                    (
                        await asyncio.to_thread(
                            git.git, "rev-parse", "--verify", "HEAD^{commit}"
                        )
                    )
                    .decode("ascii")
                    .strip()
                )
                if tip != revision:
                    data = {
                        "revision": tip if git_safe.HASH.fullmatch(tip) else None,
                        "status": "STALE",
                    }
            # A logout, project rebind or policy change while Git was reading
            # must take precedence even when the requested commit matched.
            config()
            if auth.check(request)["role"] != "control" and path is not None:
                raise HTTPException(403)
            current, latest = project_git(e, pid)
            require(project == current and git.repo == latest.repo, "project changed")
            check_profile()
        except (ValueError, RuntimeError, OSError):
            raise HTTPException(409, "Project files unavailable") from None
        response.headers["Cache-Control"] = "no-store"
        return data

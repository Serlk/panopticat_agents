"""Private, read-only directory snapshots for Atlas. Never a provider grant."""

import hashlib
import json
import os
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field, StrictBool

from . import cloud, discovery, file_view, git_safe, profiles, registry, structure
from .policy import ROOT, Strict, require

PREFIX = "folder:"
MAX_BYTES = 8 * 1024**2
MAX_ENTRIES = 12000
MAX_FILES = 2048
MAX_DEPTH = 16
SKIP = {s.casefold() for s in discovery.SKIP} | {
    "private",
    "backup",
    "backups",
    "keys",
    "ssh",
    "vpn",
    "logs",
    "cache",
    "tmp",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS folder_grants(
 project TEXT PRIMARY KEY, binding TEXT NOT NULL, generation TEXT NOT NULL,engineering INTEGER NOT NULL);
"""


def key(pid):
    require(file_view.PROJECT_ID.fullmatch(pid), "invalid project")
    return PREFIX + pid


def granted(e, pid):
    return e.db.execute(
        "SELECT binding,generation,engineering FROM folder_grants WHERE project=?",
        (pid,),
    ).fetchone()


def eligible(e, pid):
    """Only registered, user-owned, non-Git directories below home."""
    key(pid)
    root = registry.verify(e, pid)
    home = cloud.home()
    require(
        e.cfg.agent_rag and not e.archived(pid) and discovery.visible(root, home),
        "inactive folder",
    )
    require(
        pid not in e.cfg.allowed_projects
        and all(
            Path(p.path).expanduser() != root for p in e.cfg.allowed_projects.values()
        ),
        "explicit project",
    )
    for reserved in (e.root, ROOT):
        require(
            not root.is_relative_to(reserved) and not reserved.is_relative_to(root),
            "reserved root",
        )
    for directory in (root, *root.parents):
        if directory == home:
            break
        require(not os.path.lexists(directory / ".git"), "git boundary")
    st = root.stat()
    require(st.st_uid == os.getuid() and not st.st_mode & 0o022, "unsafe root")
    version, p = profiles.stored(e, pid)
    require(p.lifecycle_stage not in ("ARCHIVED", "PAUSED"), "inactive profile")
    binding = hashlib.sha256(
        json.dumps([pid, str(root), st.st_dev, st.st_ino]).encode()
    ).hexdigest()
    return root, binding, version, p, st


def resolve(e, pid):
    root, stamp, version, p, st = eligible(e, pid)
    grant = granted(e, pid)
    require(grant and grant[0] == stamp, "local indexing not enabled")
    prefix = str(root) + "/"
    nested = tuple(
        sorted(
            row[0][len(prefix) :]
            for row in e.db.execute(
                "SELECT root FROM registry WHERE substr(root,1,?)=?",
                (len(prefix), prefix),
            )
        )
    )
    game = pid == "vehicledemo" or root.name.casefold() == "vehicledemo"
    pin = (
        version,
        str(root),
        st.st_dev,
        st.st_ino,
        (),
        grant[1],
        nested,
        game,
        bool(grant[2]),
    )
    return pin, p, Snapshot(root, pin), game


def source(e, pid, client=False):
    from . import memory

    if pid.startswith(PREFIX):
        require(not client, "local only")
        return resolve(e, pid.removeprefix(PREFIX))
    return memory.scope(e, pid, client)


def available(e, pid):
    if not granted(e, pid):
        return False
    try:
        resolve(e, pid)
        return True
    except (ValueError, OSError, RuntimeError, KeyError):
        return False


@dataclass
class Snapshot:
    root: Path
    pin: tuple
    files: dict = field(default_factory=dict, repr=False)
    revision: str = ""
    skipped: int = 0

    def head(self):
        if self.revision:
            return self.revision
        from . import memory

        nested = set(self.pin[6])
        budget = MAX_BYTES
        examined = 0
        files = {}

        def visit(fd, prefix, depth):
            nonlocal budget, examined
            info = os.fstat(fd)
            if (
                info.st_dev != self.pin[2]
                or info.st_uid != os.getuid()
                or info.st_mode & 0o022
            ):
                raise ValueError("directory changed")
            if depth == 0:
                require(info.st_ino == self.pin[3], "root changed")
            if examined >= MAX_ENTRIES:
                self.skipped += 1
                return
            with os.scandir(fd) as entries:
                names = []
                for ent in entries:
                    examined += 1
                    if examined > MAX_ENTRIES:
                        # An incomplete directory might contain a repository marker.
                        # Discard this directory, never select by readdir order.
                        self.skipped += 1
                        return
                    names.append(ent.name)
            if (
                ".git" in names
                or (depth and ".panopticat.toml" in names)
                or {"HEAD", "objects", "refs"}.issubset(names)
            ):
                require(depth, "repository changed")
                return
            for name in sorted(names):
                path = prefix + name
                if (
                    (
                        name.startswith(".")
                        and not (self.pin[8] and path == ".engineering")
                    )
                    or name.casefold() in SKIP
                    or path in nested
                    or len(path) > 220
                    or not path.isprintable()
                    or not file_view.permitted(path, (), self.pin[7])
                ):
                    continue
                child = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if (
                    child.st_dev != info.st_dev
                    or child.st_uid != os.getuid()
                    or child.st_mode & 0o022
                ):
                    continue
                if stat.S_ISDIR(child.st_mode):
                    if depth >= MAX_DEPTH:
                        self.skipped += 1
                        continue
                    sub = os.open(
                        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=fd
                    )
                    try:
                        visit(sub, path + "/", depth + 1)
                    finally:
                        os.close(sub)
                    continue
                if (
                    not stat.S_ISREG(child.st_mode)
                    or child.st_nlink != 1
                    or Path(name).suffix.lower() not in memory.CODE | memory.DOCS
                    or not (
                        (
                            self.pin[8]
                            and path.startswith(".engineering/")
                            and path.lower().endswith(".md")
                            and memory.safe(path)
                        )
                        or structure.suitable(path, (), self.pin[7])
                    )
                ):
                    continue
                if not 0 < child.st_size <= file_view.PREVIEW:
                    self.skipped += 1
                    continue
                if len(files) >= MAX_FILES or child.st_size > budget:
                    self.skipped += 1
                    continue
                with os.fdopen(
                    os.open(
                        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
                    ),
                    "rb",
                ) as stream:
                    before = os.fstat(stream.fileno())
                    require(
                        stat.S_ISREG(before.st_mode)
                        and before.st_nlink == 1
                        and os.path.samestat(before, child)
                        and before.st_ctime_ns == child.st_ctime_ns,
                        "file changed",
                    )
                    blob = stream.read(child.st_size)
                    require(
                        len(blob) == child.st_size
                        and os.fstat(stream.fileno()).st_ctime_ns == child.st_ctime_ns,
                        "file changed",
                    )
                budget -= len(blob)
                if file_view.text_preview(blob, "")["status"] != "TEXT":
                    self.skipped += 1
                    continue
                files[path] = (hashlib.sha256(blob).hexdigest(), blob)
            require(os.fstat(fd).st_ctime_ns == info.st_ctime_ns, "directory changed")

        parent = git_safe.open_path(self.root, directory=True)
        try:
            fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=parent)
            try:
                visit(fd, "", 0)
            finally:
                os.close(fd)
        finally:
            os.close(parent)
        self.files = files
        self.revision = hashlib.sha256(
            json.dumps(
                ["local-folder-v1", self.pin, self.entries(), self.skipped],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        return self.revision

    def entries(self):
        return [
            (name, digest, len(blob)) for name, (digest, blob) in self.files.items()
        ]

    def read(self, name, digest, size):
        entry = self.files.get(name)
        require(
            entry and entry[0] == digest and len(entry[1]) == size,
            "folder snapshot changed",
        )
        return entry[1]


def purge(e, pid):
    from . import atlas

    namespace = key(pid)
    atlas.clear(e.db, namespace)
    for table in ("memory_vectors", "memory_scans"):
        e.db.execute("DELETE FROM " + table + " WHERE project=?", (namespace,))
    cache = getattr(e, "query_vectors", {})
    for k in list(cache):
        if k[0] == namespace:
            cache.pop(k, None)


class Change(Strict):
    engineering: StrictBool = False
    action: Literal["inspect", "enable", "disable"]
    token: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def inspect(e, pid):
    key(pid)
    grant = granted(e, pid)
    if grant:
        state = "ON" if available(e, pid) else "STALE"
        binding = grant[1]
    else:
        _, binding, *_ = eligible(e, pid)
        if not hasattr(e, "folder_challenges"):
            e.folder_challenges = {}
        nonce = e.folder_challenges.setdefault(pid, secrets.token_hex(32))
        binding = hashlib.sha256((binding + nonce).encode()).hexdigest()
        state = "OFF"
    stats = e.db.execute(
        "SELECT total,skipped,checked FROM rag_projects WHERE project=?", (key(pid),)
    ).fetchone()
    return {
        "project": pid,
        "state": state,
        "token": binding,
        "engineering": bool(grant and grant[2]),
        "index": dict(stats) if stats and state == "ON" else None,
    }


def change(e, pid, body):
    with e.transaction():
        status = inspect(e, pid)
        if body.action == "inspect":
            return status
        enable = body.action == "enable"
        require(
            (status["state"] == "OFF") == enable and status["token"] == body.token,
            "binding changed",
        )
        purge(e, pid)
        if enable:
            binding = eligible(e, pid)[1]
            require(
                hashlib.sha256(
                    (binding + e.folder_challenges[pid]).encode()
                ).hexdigest()
                == body.token,
                "root changed",
            )
            e.db.execute(
                "INSERT INTO folder_grants VALUES(?,?,?,?)",
                (pid, binding, secrets.token_hex(32), body.engineering),
            )
        else:
            e.db.execute("DELETE FROM folder_grants WHERE project=?", (pid,))
        e.emit(
            "LOCAL_INDEX_ENABLED" if enable else "LOCAL_INDEX_DISABLED",
            project=pid,
            source="web",
        )
    getattr(e, "folder_challenges", {}).pop(pid, None)
    getattr(e, "rag_due", {}).pop(key(pid), None)
    if not enable:
        return {"project": pid, "state": "REMOVED"}
    return inspect(e, pid)


def mount(app, e, auth, config, refresh):
    @app.post("/api/folder-index/{pid}")
    async def control(pid: str, body: Change, r: Request):
        auth.check(r, True)
        config()
        try:
            status = change(e, pid, body)
        except (ValueError, RuntimeError, OSError, KeyError):
            raise HTTPException(409, "Unavailable or changed folder") from None
        if body.action != "inspect":
            refresh.invalidate()
        return status

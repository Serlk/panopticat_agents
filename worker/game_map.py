"""Approved local snapshot receipt. No execution, repository config or cloud enrollment."""

import hashlib
import json
import os
import re
import stat
import struct
import time
import zlib
from pathlib import Path

from . import discovery, registry
from .admin import identity
from .events import public
from .game_assets import ASSETS, IMAGES, LIMITS, decode, glb, png
from .policy import SENSITIVE_PATTERN, require

PID = "vehicledemo"
MAP = "docs/engine/vehicledemo.json"
DOCS = {
    "architecture": "docs/ENGINE_MAP.md",
    "gameplay": "docs/GDD.md",
    "rendering": "docs/engine/ASSETS.md",
    "physics": "docs/engine/PHYSICS.md",
    "assets": "docs/ASSET_PIPELINE.md",
    "benchmarks": "docs/PERFORMANCE.md",
    "debt": "docs/ENGINE_MIGRATION.md",
    "bugs": "docs/KNOWN_ISSUES.md",
    "milestones": "docs/ROADMAP.md",
}
VIEWS = {**DOCS, "preview": ASSETS["model"], "subsystems": MAP, "review": None}
DOCS = {**DOCS, "pilot": "docs/engine/PILOT.md"}
INVALID = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    RecursionError,
    OverflowError,
    struct.error,
    zlib.error,
)
MAX_MAP = 64 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def path_parts(path):
    require(
        isinstance(path, str)
        and len(path) <= 220
        and re.fullmatch(r"[a-zA-Z0-9_./+-]+", path),
        "invalid path",
    )
    parts = path.split("/")
    require(
        len(parts) <= 15
        and all(
            v not in {"", ".", ".."}
            and (not v.startswith(".") or i == 0 and v == ".agents")
            for i, v in enumerate(parts)
        ),
        "unsafe path",
    )
    require(
        parts[0] in {"native", "game", "docs", "tools", ".agents"}
        and (parts[0] != ".agents" or path.startswith(".agents/skills/")),
        "scope",
    )
    return parts


def read(root, path, limit):
    # No symlink in any component. Pin directories while walking. Read regular files only.
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", directory)
    try:
        parts = path_parts(path)
        for part in (*root.parts[1:], *parts[:-1]):
            child = os.open(part, directory, dir_fd=fd)
            os.close(fd)
            fd = child
        raw = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(raw, "rb") as f:
            s = os.fstat(raw)
            require(
                stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and 0 < s.st_size <= limit,
                "unsafe file",
            )
            data = f.read(limit + 1)
            require(
                len(data) == s.st_size
                and os.fstat(raw).st_ctime_ns == s.st_ctime_ns
                and os.fstat(raw).st_mtime_ns == s.st_mtime_ns,
                "changed file",
            )
            return data, {"sha": digest(data), "bytes": len(data), "mtime": s.st_mtime}
    finally:
        os.close(fd)


def parse(raw):
    require(len(raw) <= MAX_MAP and not SENSITIVE_PATTERN.search(raw), "map limit")
    m = decode(raw)
    require(
        set(m)
        == {
            "project",
            "schema",
            "views",
            "preview_images",
            "skills",
            "subsystems",
            "pilot",
        }
        and m["project"] == PID
        and type(m["schema"]) is int
        and m["schema"] == 1,
        "unsupported map",
    )
    require(
        m["views"] == VIEWS and sorted(m["preview_images"]) == sorted(IMAGES.values()),
        "unknown source",
    )
    for group in ("skills", "subsystems", "pilot"):
        entries = m[group]
        require(
            isinstance(entries, dict)
            and 0 < len(entries) <= 64
            and all(re.fullmatch(r"[a-z][a-z0-9-]{0,62}", key) for key in entries),
            "invalid id",
        )
        for key, row in entries.items():
            if group == "skills":
                require(key.startswith("vehicledemo-"), "skill scope")
                paths = row
            else:
                deps = row["depends_on"]
                require(
                    isinstance(deps, list)
                    and len(set(deps)) == len(deps)
                    and set(deps) <= entries.keys(),
                    "unknown dependency",
                )
                if group == "pilot":
                    require(
                        set(row) == {"depends_on", "evidence", "subsystem"}
                        and row["subsystem"] in m["subsystems"],
                        "unknown subsystem",
                    )
                    paths = [row["evidence"]]
                else:
                    require(
                        set(row) == {"depends_on", "paths", "skill"}
                        and row["skill"] in m["skills"],
                        "unknown skill",
                    )
                    paths = row["paths"]
            require(isinstance(paths, list) and 0 < len(paths) <= 64, "empty paths")
            for path in paths:
                path_parts(path)
        if group != "skills":
            remaining = set(entries)
            while remaining:
                leaves = {
                    k
                    for k in remaining
                    if not remaining.intersection(entries[k]["depends_on"])
                }
                require(leaves, "cyclic graph")
                remaining -= leaves
    return m


def reference(root, path):
    """Check only the presence of a mapped location, never open source or instructions."""
    here = root
    for part in path_parts(path):
        here = here / part
        try:
            meta = here.lstat()
        except FileNotFoundError:
            return False
        require(not stat.S_ISLNK(meta.st_mode), "linked reference")
    return stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1


def references(root, m):
    paths = {p for row in m["subsystems"].values() for p in row["paths"]}
    paths.update(p for values in m["skills"].values() for p in values)
    paths.update(row["evidence"] for row in m["pilot"].values())
    require(len(paths) <= 256, "reference bound")
    return [p for p in sorted(paths) if not reference(root, p)]


def head(root):
    rev = discovery.metadata(root)[1]
    require(re.fullmatch("[a-f0-9]{40}(?:[a-f0-9]{24})?", rev), "unknown revision")
    return rev


def register(e, root, map_digest, *, documents=False, preview=False):
    root = Path(root)
    require(
        root.is_absolute()
        and root.resolve(strict=True) == root
        and (root / ".git").is_dir()
        and not (root / ".git").is_symlink(),
        "plain root",
    )
    require(
        PID not in e.cfg.allowed_projects
        and all(
            root != Path(p.path).expanduser() for p in e.cfg.allowed_projects.values()
        ),
        "WATCH required",
    )
    old = e.db.execute("SELECT id FROM registry WHERE root=?", (str(root),)).fetchone()
    if old and old[0] != PID:
        require(
            old[0].startswith("watch-")
            and not e.db.execute(
                "SELECT 1 FROM jobs WHERE project=?", (old[0],)
            ).fetchone(),
            "occupied project",
        )
    git = head(root)
    repo = identity(root)
    raw, meta = read(root, MAP, MAX_MAP)
    require(meta["sha"] == map_digest, "unapproved map")
    references(root, parse(raw))
    pins = {"map": meta}
    for key, path in {**DOCS, **ASSETS}.items():
        allowed = preview if key in ASSETS else documents
        if not allowed:
            pins[key] = {"status": "not_permitted"}
            continue
        try:
            raw, item = read(root, path, LIMITS.get(key, 131072))
            if key in ASSETS:
                if key == "model":
                    item.update(glb(raw))
                else:
                    item["dimensions"] = png(raw)
            else:
                document(raw)
            pins[key] = item
        except INVALID as err:
            pins[key] = {
                "status": "missing" if isinstance(err, FileNotFoundError) else "invalid"
            }
    # Only approve a consistent set, including files that are not in Git.
    for key, item in pins.items():
        if "sha" in item:
            path = {"map": MAP, **DOCS, **ASSETS}[key]
            require(
                read(root, path, LIMITS.get(key, 131072))[1]["sha"] == item["sha"],
                "changed during capture",
            )
    require(head(root) == git and repo == identity(root), "repository changed")
    revision = digest(json.dumps([git, pins], sort_keys=True).encode())
    require(e.register(root, PID, watch=True) == PID, "registration")
    with e.transaction():
        e.db.execute(
            "CREATE TABLE IF NOT EXISTS game_binding(project TEXT PRIMARY KEY,repo TEXT,head TEXT,revision TEXT,pins TEXT,created REAL)"
        )
        e.db.execute(
            "INSERT OR REPLACE INTO game_binding VALUES(?,?,?,?,?,?)",
            (PID, repo, git, revision, json.dumps(pins), time.time()),
        )
        e.emit(
            "GAME_MAP_REGISTERED",
            project=PID,
            source="local",
            payload={"revision": revision},
        )
    return revision


def binding(e):
    if not e.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='game_binding'"
    ).fetchone():
        return None
    row = e.db.execute("SELECT * FROM game_binding WHERE project=?", (PID,)).fetchone()
    if not row or e.archived(PID):
        return None
    root = registry.verify(e, PID)
    require(
        identity(root) == row["repo"]
        and PID not in e.cfg.allowed_projects
        and not any(
            root == Path(p.path).expanduser() for p in e.cfg.allowed_projects.values()
        ),
        "wrong binding",
    )
    return root, dict(row) | {"pins": json.loads(row["pins"])}


def check(root, b, key):
    pin = b["pins"][key]
    if "status" in pin:
        return pin["status"], None
    try:
        path = {"map": MAP, **DOCS, **ASSETS}[key]
        raw, item = read(root, path, LIMITS.get(key, 131072))
        if item["sha"] != pin["sha"]:
            return "revision_mismatch", None
        return "ok", raw
    except INVALID as ex:
        return ("missing" if isinstance(ex, FileNotFoundError) else "invalid"), None


def current(root, b):
    if head(root) != b["head"] or identity(root) != b["repo"]:
        return "revision_mismatch", None
    status, raw = check(root, b, "map")
    if status != "ok":
        return status, None
    return "ok", parse(raw)


def document(raw):
    require(not SENSITIVE_PATTERN.search(raw) and b"\x00" not in raw, "unsafe document")
    # Plain text, never HTML. Do not retain command blocks or turn links into requests.
    result = []
    code = False
    for line in raw.decode().splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            code = not code
            continue
        if not code:
            line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
            line = re.sub(r"(?:https?|file)://\S+|/(?:home|Users)/\S+", "[…]", line)
            result.append(public(line))
    return "\n".join(result)[:65536]


def snapshot(root, b):
    status, m = current(root, b)
    info = {
        "revision": b["revision"],
        "head": b["head"],
        "created": b["created"],
        "status": status,
        "files": {},
    }
    if not m:
        return info
    info["map"] = m
    info["missing_references"] = references(root, m)
    info["local_skills"] = [
        k for k in m["skills"] if reference(root, ".agents/skills/" + k + "/SKILL.md")
    ]
    for key in [*DOCS, *ASSETS]:
        pin = b["pins"][key]
        if key in ASSETS:
            state = pin.get("status", "ok")
            if state == "ok":
                try:
                    path = root / ASSETS[key]
                    if (
                        path.resolve(strict=True) != path
                        or path.stat().st_size != pin["bytes"]
                        or path.stat().st_mtime != pin["mtime"]
                    ):
                        state = "revision_mismatch"
                except INVALID:
                    state = "missing"
        else:
            state, _ = check(root, b, key)
        info["files"][key] = {**pin, "status": state}
    return info

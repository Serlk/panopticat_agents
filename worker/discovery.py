"""Local project index. Never evaluate repository config, hooks or worktree pointers."""

import asyncio
import os
import re
import stat
import tomllib
from collections import deque
from pathlib import Path

SKIP = {
    "node_modules",
    "vendor",
    "__pycache__",
    "target",
    "dist",
    "build",
    "venv",
    "coverage",
    "Pods",
    "out",
    "secrets",
    "credentials",
}


def plain(path, size=2048):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a file")
        return f.read(size).decode().strip()


def metadata(root):
    unknown = "UNKNOWN"
    git = root / ".git"
    try:
        if git.resolve(strict=True) != git or not git.is_dir():
            return unknown, unknown
        head = plain(git / "HEAD")
        branch = unknown
        if head.startswith("ref: refs/heads/"):
            ref = head[5:]
            if not re.fullmatch(r"refs/heads/[\w./-]+", ref) or ".." in ref:
                return unknown, unknown
            branch = ref[11:]
            if (git / ref).resolve() != git / ref:
                return branch, unknown
            try:
                head = plain(git / ref)
            except FileNotFoundError:
                head = next(
                    (
                        x.split(" ")[0]
                        for x in plain(git / "packed-refs", 262144).splitlines()
                        if x.endswith(" " + ref)
                    ),
                    "",
                )
        return branch, head if re.fullmatch(
            r"[a-f0-9]{40}(?:[a-f0-9]{24})?", head
        ) else unknown
    except (OSError, ValueError, RuntimeError):
        return unknown, unknown


def visible(root, home):
    try:
        return (
            root.is_relative_to(home)
            and root != home
            and all(
                not x.startswith(".") and x not in SKIP
                for x in root.relative_to(home).parts
            )
            and root.resolve(strict=True) == root
            and root.is_dir()
            and str(root).isprintable()
        )
    except (ValueError, OSError, RuntimeError):
        return False


def discover(home):
    found = set()
    try:
        keys = tomllib.loads(plain(home / ".codex/config.toml", 2**21)).get(
            "projects", {}
        )
        if isinstance(keys, dict):
            for name in list(keys)[:512]:
                root = Path(name)
                if visible(root, home):
                    found.add(root)
    except (OSError, ValueError):
        pass
    queue = deque([(home / "Documents", 0), (home / "dev", 0)])
    remaining = 40000
    while queue and remaining > 0 and len(found) < 1024:
        root, depth = queue.popleft()
        if not visible(root, home):
            continue
        try:
            git = root / ".git"
            if not git.is_symlink() and (git.is_dir() or git.is_file()):
                found.add(root)
                continue
            if depth >= 5:
                continue
            with os.scandir(root) as items:
                for item in items:
                    remaining -= 1
                    if remaining < 0:
                        break
                    if (
                        not item.name.startswith(".")
                        and item.name not in SKIP
                        and item.is_dir(follow_symlinks=False)
                    ):
                        queue.append((Path(item.path), depth + 1))
        except OSError:
            continue
    return sorted(found)


async def scan(e):
    if getattr(e, "scanning", False):
        return
    e.scanning = True
    try:
        for root in await asyncio.to_thread(discover, Path.home()):
            try:
                e.register(root, watch=True)
            except (OSError, ValueError, RuntimeError):
                continue
    finally:
        e.scanning = False


async def monitor(e):
    while True:
        await scan(e)
        await asyncio.sleep(300)

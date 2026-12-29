"""Offline Git projections over the existing project registry and event bus."""

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import HTTPException, Request

from . import git_safe, registry
from .discovery import SKIP
from .events import public
from .policy import SENSITIVE_PATTERN, clean, require

PER_PAGE = 64
CATALOG_PAGE = 32
FILE_PAGE = 128
DIFF_PAGE = 32 * 1024
CACHE_SECONDS = 30
CATALOG_SECONDS = 300
SECRET_PATH = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:$|[./])|credentials(?:$|[./])|"
    r"id_(?:rsa|ed25519|ecdsa)(?:$|[./])|\.ssh/|\.aws/|\.gnupg/)|\.(?:pem|pfx|key)$"
)
EMAIL = re.compile(r"[\w.+%-]+@[\w.-]+")


def decode(raw):
    return raw.decode("utf-8", errors="backslashreplace")


def safe_path(raw):
    path = decode(raw)
    return (
        "[redacted]" if SECRET_PATH.search(path) else public(path.replace("\r", r"\r"))
    )


def safe_text(raw, limit=2048):
    return EMAIL.sub("[email redacted]", clean(decode(raw), limit))


def file_row(path, index, worktree, kind, previous=None):
    row = {"path": safe_path(path), "index": index, "worktree": worktree, "kind": kind}
    if previous is not None:
        row["previous_path"] = safe_path(previous)
    return row


def porcelain(raw):
    """Parse Git porcelain v2. Rename sources are a distinct NUL field."""
    headers = {}
    files = []
    items = iter(raw.split(b"\0"))
    for entry in items:
        marker = entry[:1]
        if marker == b"#":
            key, _, value = entry[2:].partition(b" ")
            headers[decode(key)] = decode(value)
        elif marker in (b"?", b"!"):
            unknown = marker == b"?"
            files.append(
                file_row(
                    entry[2:],
                    "?" if unknown else "!",
                    ".",
                    "untracked" if unknown else "ignored",
                )
            )
        elif marker in (b"1", b"2", b"u"):
            fields = entry.split(b" ", {b"1": 8, b"2": 9, b"u": 10}[marker])
            xy = decode(fields[1])
            kind = (
                "conflict"
                if marker == b"u"
                else "renamed"
                if marker == b"2"
                else "tracked"
            )
            files.append(
                file_row(
                    fields[-1],
                    xy[0],
                    xy[1],
                    kind,
                    next(items) if marker == b"2" else None,
                )
            )
    return headers, files


def name_status(raw):
    items = iter(raw.split(b"\0"))
    result = []
    for value in items:
        if not value:
            continue
        change = chr(value[0])
        path = next(items)
        if change in {"R", "C"}:
            result.append(
                file_row(
                    next(items),
                    change,
                    ".",
                    "renamed" if change == "R" else "copied",
                    path,
                )
            )
        else:
            result.append(file_row(path, change, ".", "tracked"))
    return result


def page(items, offset, limit, key):
    return {
        key: items[offset : offset + limit],
        "next_offset": offset + limit if len(items) > offset + limit else None,
    }


def identify(common):
    return hashlib.sha256(os.fsencode(common)).hexdigest()[:24]


def looks_like_git(path):
    return (
        (path / ".git").exists()
        or (path / "HEAD").is_file()
        and (path / "objects").is_dir()
    )


def discover(root):
    """Bounded traversal inside one verified root. Ignore nested symlink directories."""
    queue = deque([(root, 0)])
    found = []
    remaining = 1200
    while queue and remaining > 0 and len(found) < 32:
        path, depth = queue.popleft()
        try:
            if looks_like_git(path):
                try:
                    found.append(git_safe.layout(path, root))
                except (OSError, ValueError):
                    if path == root:
                        # Keep a refused linked root visible without following its pointer.
                        found.append(git_safe.Layout(root, root, root, "unavailable"))
            if depth >= 3:
                continue
            with os.scandir(path) as entries:
                for entry in entries:
                    remaining -= 1
                    if remaining <= 0:
                        break
                    if (
                        not entry.name.startswith(".")
                        and entry.name not in SKIP
                        and entry.is_dir(follow_symlinks=False)
                    ):
                        queue.append((Path(entry.path), depth + 1))
        except OSError:
            continue
    return found


def state_in_progress(directory):
    operations = {
        "MERGE_HEAD": "MERGE",
        "rebase-apply": "REBASE",
        "rebase-merge": "REBASE",
        "CHERRY_PICK_HEAD": "CHERRY_PICK",
        "REVERT_HEAD": "REVERT",
    }
    return list(
        dict.fromkeys(
            name
            for marker, name in operations.items()
            if not (directory / marker).is_symlink() and (directory / marker).exists()
        )
    )


def branch_refs(git, *scopes):
    fmt = "%(refname)%00%(objectname)%00%(HEAD)%00%(upstream:short)%00%(*objectname)%00%(symref)"
    raw = git.git(
        "for-each-ref", "--sort=refname", "--count=2048", "--format=" + fmt, *scopes
    )
    items = []
    for record in raw.splitlines():
        ref, head, current, upstream, peeled, target = record.split(b"\0")
        prefix = ref.split(b"/", 2)[1]
        items.append(
            {
                "name": safe_path(ref.split(b"/", 2)[2]),
                "head": decode(peeled or head),
                "kind": {b"heads": "local", b"remotes": "remote", b"tags": "tag"}[
                    prefix
                ],
                "current": current == b"*",
                "upstream": safe_path(upstream) or None,
                "target": safe_path(target) or None,
            }
        )
    return items


def worktrees(git, boundary=None):
    raw = git.git("worktree", "list", "--porcelain", "-z")
    items = []
    state = {}
    for entry in raw.split(b"\0"):
        key, _, value = entry.partition(b" ")
        if key == b"worktree":
            state = {"path": value}
        elif key in {b"HEAD", b"branch", b"prunable", b"detached", b"locked"}:
            state[decode(key)] = value if value else True
        elif not entry and state:
            path = state["path"]
            if path in {b"/work", b"/g", b"/g/.git", b"/common"}:
                common = git.repo.common
                path = os.fsencode(
                    common.parent if common.name == ".git" else git.repo.root
                )
            accessible = path == os.fsencode(git.repo.root)
            if boundary and not accessible:
                try:
                    related = git_safe.layout(Path(os.fsdecode(path)), boundary)
                    accessible = related.common == git.repo.common
                except (OSError, ValueError, RuntimeError):
                    pass
            items.append(
                {
                    "path": safe_path(path) if accessible else None,
                    "head": decode(state["HEAD"])
                    if isinstance(state.get("HEAD"), bytes)
                    else None,
                    "branch": safe_path(state["branch"].removeprefix(b"refs/heads/"))
                    if isinstance(state.get("branch"), bytes)
                    else None,
                    "detached": bool(state.get("detached")),
                    "accessible": accessible,
                    "locked": bool(state.get("locked")),
                    "prunable": bool(state.get("prunable")),
                }
            )
            state = {}
    return items


def read_status(git, ignored=False):
    if git.repo.repository_type == "bare":
        refs = branch_refs(git, "refs/heads")
        current = next((entry for entry in refs if entry["current"]), None)
        files = []
        values = (
            {"branch.head": current["name"], "branch.oid": current["head"]}
            if current
            else {}
        )
    else:
        raw = git.git(
            "status",
            "--porcelain=v2",
            "--branch",
            "-z",
            "--untracked-files=normal",
            "--ignore-submodules=all",
            "--ignored=matching" if ignored else "--no-ignored",
        )
        values, files = porcelain(raw)
    upstream = public(values.get("branch.upstream", "")) or None
    delta = values.get("branch.ab", "").split()
    ahead, behind = (
        (int(value.lstrip("+-")) for value in delta)
        if len(delta) == 2
        else (None, None)
    )
    head = values.get("branch.oid", "")
    branch = values.get("branch.head", "")
    tracked = [item for item in files if item["kind"] not in {"ignored", "untracked"}]
    conflicts = sum(item["kind"] == "conflict" for item in tracked)
    operations = state_in_progress(git.repo.directory)
    status = (
        "BARE"
        if git.repo.repository_type == "bare"
        else (
            "CONFLICT"
            if conflicts
            else "DIRTY"
            if any(item["kind"] != "ignored" for item in files)
            else "CLEAN"
        )
    )
    refs = branch_refs(git, "refs/remotes") if git.remotes else []
    default_candidates = [
        item["target"].removeprefix("refs/remotes/").split("/", 1)[-1]
        for item in refs
        if item["target"] and item["name"].endswith("/HEAD")
    ]
    remote_head = next(
        (item["head"] for item in refs if item["name"] == upstream), None
    )
    return (
        {
            "branch": public(branch) if branch and branch != "(detached)" else None,
            "head": head if git_safe.HASH.fullmatch(head) else None,
            "upstream": upstream,
            "ahead": ahead,
            "behind": behind,
            "branch_state": "DETACHED"
            if branch == "(detached)"
            else "UNBORN"
            if head == "(initial)"
            else "ATTACHED",
            "status": status,
            "staged": sum(item["index"] != "." for item in tracked),
            "modified": sum(item["worktree"] != "." for item in tracked),
            "untracked": sum(item["kind"] == "untracked" for item in files),
            "conflicts": conflicts,
            "operations": operations,
            "remote_status": "STALE" if git.remotes else "NO_REMOTE",
            "remotes": sorted(git.remotes),
            "remote_hosts": git.remotes,
            "known_remote_head": remote_head,
            "default_branch": default_candidates[0]
            if len(set(default_candidates)) == 1
            else None,
            "worktrees": len(worktrees(git)),
            "scanned_at": time.time(),
        },
        files,
    )


def commits(git, ref, offset, *, single=False):
    fmt = "%H%x00%P%x00%ct%x00%s%x00%an%x00%cn"
    revisions = ["--end-of-options", ref, "--"] if ref else ["--all"]
    if not ref:
        try:
            head = git.git("rev-parse", "--verify", "HEAD").strip().decode()
        except git_safe.GitError:
            pass
        else:
            if git_safe.HASH.fullmatch(head):
                revisions += [head, "--"]
    raw = git.git(
        "log",
        "-z",
        "--no-show-signature",
        "--no-notes",
        "--no-use-mailmap",
        "--topo-order",
        f"--skip={offset}",
        f"--max-count={1 if single else PER_PAGE + 1}",
        "--format=" + fmt,
        *revisions,
    )
    items = []
    tokens = raw.removesuffix(b"\0").split(b"\0") if raw else []
    for i in range(0, len(tokens), 6):
        head, parents, date, message, author, committer = tokens[i : i + 6]
        items.append(
            {
                "hash": decode(head),
                "parents": decode(parents).split(),
                "timestamp": int(date),
                "message": safe_text(message, 600),
                "author": safe_text(author, 256),
                "committer": safe_text(committer, 256),
            }
        )
    return items


DIFF_OPTIONS = (
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--find-renames=50%",
    "-l200",
    "--ignore-submodules=none",
)
DIFF_EXCLUDES = tuple(
    ":(exclude,glob,icase)**/" + pattern
    for pattern in (
        ".env",
        ".env.*",
        "credentials",
        "credentials.*",
        "id_*",
        ".ssh/**",
        ".aws/**",
        ".gnupg/**",
        "*.key",
        "*.pem",
        "*.pfx",
    )
)
PRIVATE_CONTENT = re.compile(
    rb"(?i)-----BEGIN [^-]+PRIVATE KEY|\b(?:sk-|ghp_|github_pat_|AKIA)[a-zA-Z0-9_-]{12,}"
)


def diff(git, ref, other, offset):
    if ref in ("", "working"):
        command = ["diff"]
    elif ref == "staged":
        command = ["diff", "--cached"]
    elif other:
        command = ["diff", ref, other]
    else:
        command = [
            "diff-tree",
            "--root",
            "--diff-merges=first-parent",
            "-r",
            "-p",
            "--no-commit-id",
            ref,
        ]
    remainder = ("--", *DIFF_EXCLUDES)
    raw = git.git(command[0], *DIFF_OPTIONS, *command[1:], *remainder)
    if SENSITIVE_PATTERN.search(raw) or PRIVATE_CONTENT.search(raw):
        return {
            "text": "",
            "next_offset": None,
            "truncated": False,
            "status": "REDACTED",
        }
    text = safe_text(raw, git_safe.LIMIT)
    end = offset + DIFF_PAGE
    return {
        "text": text[offset:end],
        "next_offset": end if end < len(text) else None,
        "truncated": False,
    }


def submodules(git, boundary):
    items = []
    pending = deque([(git, 0)])
    seen = {git.repo.root}
    deadline = time.monotonic() + 8
    while pending and len(items) < 16 and time.monotonic() < deadline:
        parent, depth = pending.popleft()
        raw = parent.git("ls-files", "--stage", "-z")
        gitlinks = {}
        for record in raw.split(b"\0"):
            traits, _, path = record.partition(b"\t")
            if traits.startswith(b"160000 "):
                _, head, stage = traits.split()
                gitlinks[path] = head, stage
        for path, (head, stage) in gitlinks.items():
            if len(items) >= 16 or time.monotonic() >= deadline:
                break
            folder = parent.repo.root / os.fsdecode(path)
            report = {
                "path": safe_path(os.fsencode(folder.relative_to(git.repo.root))),
                "expected": decode(head),
                "head": None,
                "status": "UNINITIALIZED",
            }
            items.append(report)
            if stage != b"0":
                report["status"] = "CONFLICT"
                continue
            try:
                require(
                    folder.is_relative_to(git.repo.root) and ".." not in folder.parts,
                    "invalid submodule",
                )
                nested = git_safe.layout(folder, boundary)
                instance = Git(nested)
                target = instance.git("rev-parse", "--verify", "HEAD").strip()
                report["head"] = decode(target)
                if target != head:
                    report["status"] = "DIVERGED"
                else:
                    _, files = read_status(instance)
                    report["status"] = "DIRTY" if files else "CURRENT"
                if depth < 2 and nested.root not in seen:
                    seen.add(nested.root)
                    pending.append((instance, depth + 1))
            except git_safe.GitError as error:
                if error.status != "NOT_GIT":
                    report["status"] = error.status
            except FileNotFoundError:
                report["status"] = "MISSING"
            except (OSError, ValueError):
                report["status"] = "BLOCKED"
    return items


Git = git_safe.Git


def lfs_status(git):
    # The watched object store stays local. A pointer is verified against the
    # standard short on-disk representation before checking its local object.
    if git.repo.repository_type == "bare":
        return {"status": "UNSUPPORTED", "objects": 0, "missing": 0}
    try:
        attrs = git_safe.read(git.repo.root / ".gitattributes", 32768)
    except FileNotFoundError:
        attrs = b""
    if b"filter=lfs" not in attrs:
        return {"status": "NOT_DETECTED", "objects": 0, "missing": 0}
    try:
        raw = git.git(
            "grep",
            "--cached",
            "-z",
            "-l",
            "-F",
            "-e",
            "version https://git-lfs.github.com/spec/v1",
            "--",
        )
    except git_safe.GitError:
        return {"status": "UNKNOWN", "objects": 0, "missing": 0}
    paths = raw.strip(b"\0").split(b"\0")
    objects = []
    for path in paths[:12]:
        try:
            content = git.git("show", ":" + os.fsdecode(path))
        except git_safe.GitError:
            continue
        match = re.fullmatch(
            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d{1,15})\n?",
            content,
        )
        if not match:
            continue
        oid = decode(match[1])
        blob = git.repo.common / "lfs/objects" / oid[:2] / oid[2:4] / oid
        try:
            fd = git_safe.open_path(blob)
            try:
                status = (
                    "AVAILABLE"
                    if os.fstat(fd).st_size == int(match[2])
                    else "SIZE_MISMATCH"
                )
            finally:
                os.close(fd)
        except FileNotFoundError:
            status = "MISSING"
        except (OSError, ValueError):
            status = "BLOCKED"
        objects.append(
            {
                "path": safe_path(path),
                "oid": oid,
                "bytes": int(match[2]),
                "status": status,
            }
        )
    return {
        "status": "TRUNCATED" if len(paths) > 12 else "OBSERVED",
        "objects": len(objects),
        "missing": sum(item["status"] == "MISSING" for item in objects),
        "entries": objects,
    }


class Catalog:
    def __init__(self, engine):
        self.engine = engine
        self.roots = {}
        self.updated = 0.0
        self.repositories = {}
        self.statuses = {}
        self.lock = asyncio.Lock()
        self.slots = asyncio.Semaphore(3)
        self.refreshing = defaultdict(asyncio.Lock)
        self.engine.db.execute("""
            CREATE TABLE IF NOT EXISTS git_observations(
                project TEXT,repository TEXT,body TEXT NOT NULL,
                PRIMARY KEY(project,repository)
            )
        """)

    async def inventory(self):
        async with self.lock:
            roots = {}
            rows = self.engine.db.execute(
                "SELECT id FROM registry ORDER BY id"
            ).fetchall()
            for row in rows:
                try:
                    roots[row[0]] = registry.verify(self.engine, row[0])
                except (OSError, ValueError, RuntimeError):
                    continue
            if (
                self.roots == roots
                and time.monotonic() - self.updated < CATALOG_SECONDS
            ):
                return
            discovered = await asyncio.to_thread(
                lambda: {pid: discover(root) for pid, root in roots.items()}
            )
            entries = {}
            for pid, layouts in discovered.items():
                for repo in layouts:
                    repo_id = identify(repo.common)
                    entries.setdefault((pid, repo_id), repo)
            old_ids = set(self.repositories)
            self.roots, self.repositories = roots, entries
            self.updated = time.monotonic()
            for key in old_ids - entries.keys():
                self.statuses.pop(key, None)
                self.refreshing.pop(key, None)
            for pid, repo_id in entries.keys() - old_ids:
                self.engine.emit(
                    "REPOSITORY_DISCOVERED",
                    project=pid,
                    source="git",
                    payload={"repository_id": repo_id, "observation": True},
                    key=f"git:discovered:{pid}:{repo_id}",
                )

    def targets(self, pid=None):
        items = (
            (key, repo)
            for key, repo in self.repositories.items()
            if not pid or key[0] == pid
        )
        return sorted(
            items,
            key=lambda item: (item[0][0], item[1].root.name.casefold(), item[0][1]),
        )

    def target(self, pid, repo_id):
        matches = [(key, repo) for key, repo in self.targets(pid) if key[1] == repo_id]
        require(matches, "unknown repository")
        # Catalog groups worktrees by common metadata. If more than one project
        # registers that same Git instance, a scoped request selects its view.
        return matches[0]

    def record(self, key, status, binding=None):
        pid, repo_id = key
        values = {
            k: status[k]
            for k in (
                "head",
                "branch",
                "status",
                "staged",
                "modified",
                "untracked",
                "operations",
                "conflicts",
                "ahead",
                "behind",
                "worktrees",
            )
        }
        row = self.engine.db.execute(
            "SELECT body FROM git_observations WHERE project=? AND repository=?", key
        ).fetchone()
        old = json.loads(row[0]) if row else None
        previous = old.pop("history_binding", None) if old else None
        if values == old and previous == binding:
            return
        self.engine.db.execute(
            "INSERT OR REPLACE INTO git_observations VALUES(?,?,?)",
            (*key, json.dumps({**values, "history_binding": binding})),
        )
        if old is None or values == old:
            if binding and values["head"]:
                self.engine.emit(
                    "GIT_HEAD_OBSERVED",
                    project=pid,
                    source="git",
                    payload={
                        "repository_id": repo_id,
                        "observation": True,
                        "head": values["head"],
                        "replay": {"binding": binding},
                    },
                )
            return
        events = ["REPOSITORY_STATUS_CHANGED"]
        if values["head"] != old["head"]:
            events.append("HEAD_CHANGED")
        if values["branch"] != old["branch"]:
            events.append("BRANCH_CHANGED")
        if values["staged"] > old["staged"]:
            events.append("FILE_STAGED")
        if values["conflicts"] and not old["conflicts"]:
            events.append("MERGE_CONFLICT_DETECTED")
        if (
            values["ahead"]
            and values["behind"]
            and not (old["ahead"] and old["behind"])
        ):
            events.append("REMOTE_DIVERGENCE_DETECTED")
        if values["worktrees"] != old["worktrees"]:
            events.append(
                "WORKTREE_CREATED"
                if values["worktrees"] > old["worktrees"]
                else "WORKTREE_REMOVED"
            )
        for event in events:
            self.engine.emit(
                event,
                project=pid,
                source="git",
                level="warning" if event == "MERGE_CONFLICT_DETECTED" else "info",
                payload={
                    "repository_id": repo_id,
                    "observation": True,
                    **values,
                    **({"replay": {"binding": binding}} if binding else {}),
                },
            )

    async def invoke(self, key, repo, fn):
        boundary = registry.verify(self.engine, key[0])

        def read():
            if repo.repository_type == "unavailable":
                raise git_safe.GitError("BLOCKED")
            layout = git_safe.layout(repo.root, boundary)
            require(layout == repo, "repository changed")
            return fn(Git(repo), boundary)

        async with self.slots:
            return await asyncio.to_thread(read)

    async def snapshot(self, key, repo):
        async with self.refreshing[key]:
            cached = self.statuses.get(key)
            if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
                return cached[1]
            from .lab_replay import observation_binding

            stamp = observation_binding(self.engine, *key)
            try:
                status, files = await self.invoke(
                    key, repo, lambda git, _: read_status(git)
                )
            except (OSError, ValueError, IndexError, RuntimeError) as error:
                status = unavailable(error)
                files = []
            else:
                self.record(
                    key,
                    status,
                    stamp
                    if stamp and stamp == observation_binding(self.engine, *key)
                    else None,
                )
            item = (status, files)
            self.statuses[key] = (time.monotonic(), item)
            return item

    def tasks(self, key, repo):
        rows = self.engine.db.execute(
            "SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 200",
            (key[0],),
        ).fetchall()
        allowed = (
            "task_id",
            "owner",
            "status",
            "branch",
            "base_revision",
            "result_revision",
            "changed",
            "paths",
            "commit",
            "rollback",
            "pending_rollback",
            "approval",
            "tested",
            "provider",
            "reviewed",
        )
        matches = []
        for row in rows:
            task = json.loads(row[0])
            if task.get("root") != str(repo.root):
                continue
            item = {field: task.get(field) for field in allowed}
            item["tests"] = [
                {
                    field: test[field]
                    for field in ("at", "exit", "revision")
                    if field in test
                }
                for test in task.get("tests", [])[-4:]
            ]
            for field in ("paths", "changed"):
                item[field] = [
                    safe_path(str(path).encode())
                    for path in (item.get(field) or [])[:100]
                ]
            item["attempts"] = [
                {
                    field: attempt[field]
                    for field in ("provider", "at", "end", "reason", "failed")
                    if field in attempt
                }
                for attempt in task.get("attempts", [])[-12:]
            ]
            matches.append(item)
        return matches

    async def summary(self, key, repo):
        status, _ = await self.snapshot(key, repo)
        tasks = self.tasks(key, repo)
        return {
            "repository_id": key[1],
            "project_id": key[0],
            "name": public(repo.root.name),
            "root": public(repo.root),
            "repository_type": repo.repository_type,
            "active_tasks": sum(
                task["status"] in {"RUNNING", "QUEUED", "WAITING_FOR_PROVIDER"}
                for task in tasks
            ),
            "review_tasks": sum(
                task["status"] in {"REVIEW_PENDING", "APPROVED", "CHANGES_REQUESTED"}
                for task in tasks
            ),
            "last_fetch": None,
            "ci_status": "UNSUPPORTED",
            **status,
        }


def unavailable(error):
    reason = error.status if isinstance(error, git_safe.GitError) else "BLOCKED"
    return {
        "status": reason,
        "head": None,
        "branch": None,
        "upstream": None,
        "ahead": None,
        "behind": None,
        "staged": None,
        "modified": None,
        "untracked": None,
        "conflicts": None,
        "remotes": [],
        "worktrees": None,
        "remote_status": "UNKNOWN",
        "scanned_at": time.time(),
    }


def catalog(engine):
    instance = getattr(engine, "_git_catalog", None)
    if instance is None:
        instance = engine._git_catalog = Catalog(engine)
    return instance


def read_detail(git, boundary, action, ref, other, offset):
    if action == "branches":
        return page(
            branch_refs(git, "refs/heads", "refs/remotes", "refs/tags"),
            offset,
            PER_PAGE,
            "branches",
        )
    if action == "history":
        require(not ref or git_safe.HASH.fullmatch(ref), "invalid revision")
        items = commits(git, ref, offset)
        return {
            "commits": items[:PER_PAGE],
            "next_offset": offset + PER_PAGE if len(items) > PER_PAGE else None,
        }
    if action == "commit":
        require(git_safe.HASH.fullmatch(ref), "invalid revision")
        (item,) = commits(git, ref, 0, single=True)
        files = name_status(
            git.git(
                "diff-tree",
                "--root",
                "--diff-merges=first-parent",
                "-r",
                "-M",
                "--no-commit-id",
                "--name-status",
                "-z",
                ref,
                "--",
            )
        )
        return {"commit": item, **page(files, offset, FILE_PAGE, "files")}
    if action in ("diff", "compare"):
        if action == "compare":
            require(
                git_safe.HASH.fullmatch(ref) and git_safe.HASH.fullmatch(other),
                "invalid compare revisions",
            )
        require(
            ref in ("", "working", "staged")
            and not other
            or git_safe.HASH.fullmatch(ref)
            and (not other or git_safe.HASH.fullmatch(other)),
            "invalid revision",
        )
        return diff(git, ref, other, offset)
    if action == "worktrees":
        return page(worktrees(git, boundary), offset, PER_PAGE, "worktrees")
    if action == "dependencies":
        return {
            "submodules": submodules(git, boundary)
            if git.repo.repository_type != "bare"
            else [],
            "lfs": lfs_status(git),
        }
    if action == "release":
        return {
            "tags": branch_refs(git, "refs/tags")[:PER_PAGE],
            "ci_status": "UNSUPPORTED",
        }
    if action == "status":
        report, files = read_status(git, ignored=True)
        return {"repository": report, **page(files, offset, FILE_PAGE, "files")}
    raise ValueError("unknown Git operation")


def overlap_reports(tasks, planned=False):
    """Report only observed evidence, with a bounded number of pairs."""
    active_states = {
        "RUNNING",
        "QUEUED",
        "REVIEW_PENDING",
        "APPROVED",
        "WAITING_FOR_PROVIDER",
    }
    field = "paths" if planned else "changed"

    def prefixes(path):
        segments = path.split("/")
        return {"/".join(segments[:n]) for n in range(1, len(segments) + 1)}

    scopes = []
    for task in tasks:
        if task["status"] in active_states:
            paths = set(task.get(field) or []) - {"[redacted]"}
            scopes.append(
                (
                    task["task_id"],
                    paths,
                    {p: prefixes(p) for p in paths} if planned else {},
                )
            )
    results = []
    for index, (first, paths, pref) in enumerate(scopes):
        for second, other, other_pref in scopes[index + 1 :]:
            shared = (
                paths & other
                if not planned
                else (
                    {name for name, ancestors in pref.items() if ancestors & other}
                    | {
                        name
                        for name, ancestors in other_pref.items()
                        if ancestors & paths
                    }
                )
            )
            if shared:
                results.append(
                    {
                        "first_task": first,
                        "second_task": second,
                        "paths": sorted(shared),
                    }
                )
                if len(results) >= PER_PAGE:
                    return results
    return results


async def query(
    e, pid, action, repository_id="", ref="", other="", offset=0, *, root=None
):
    require(type(offset) is int and 0 <= offset <= 2**21, "invalid offset")
    require(len(ref) <= 128 and len(other) <= 128, "invalid reference")
    actions = {
        "list",
        "status",
        "branches",
        "history",
        "commit",
        "diff",
        "compare",
        "worktrees",
        "dependencies",
        "remote",
        "release",
        "tasks",
        "conflicts",
        "fetch",
        "ci",
    }
    require(action in actions, "invalid Git operation")
    if pid:
        registry.verify(e, pid)
    g = catalog(e)
    await g.inventory()
    if action == "list":
        targets = [
            (key, r) for key, r in g.targets(pid) if root is None or r.root == root
        ]
        projects = await asyncio.gather(
            *(
                g.summary(key, repo)
                for key, repo in targets[offset : offset + CATALOG_PAGE]
            )
        )
        return {
            "repositories": projects,
            "next_offset": offset + CATALOG_PAGE
            if len(targets) > offset + CATALOG_PAGE
            else None,
        }
    require(re.fullmatch(r"[a-f0-9]{24}", repository_id), "invalid repository")
    key, repo = g.target(pid, repository_id)
    require(root is None or repo.root == root, "repository not granted")
    if root is not None:
        require(
            action
            not in {"diff", "compare", "commit", "tasks", "conflicts", "dependencies"},
            "local inspection only",
        )
    if action in {"ci", "fetch"}:
        return {"status": "UNSUPPORTED"}
    if action == "tasks":
        return page(g.tasks(key, repo), offset, PER_PAGE, "tasks")
    if action == "conflicts":
        tasks = g.tasks(key, repo)
        status, _ = await g.snapshot(key, repo)
        return {
            "observed_file_overlap": overlap_reports(tasks),
            "planned_scope_overlap": overlap_reports(tasks, planned=True),
            "merge_conflicts": status["conflicts"],
        }
    if action == "remote":
        s, _ = await g.snapshot(key, repo)
        return {
            "status": s["remote_status"],
            "remotes": s["remotes"],
            "upstream": s["upstream"],
            "ahead": s["ahead"],
            "behind": s["behind"],
            "last_fetch": None,
            "known_remote_head": s.get("known_remote_head"),
        }
    if action == "status" and ref != "ignored":
        report, (_, files) = await asyncio.gather(
            g.summary(key, repo), g.snapshot(key, repo)
        )
        return {"repository": report, **page(files, offset, FILE_PAGE, "files")}
    try:
        return await g.invoke(
            key,
            repo,
            lambda git, boundary: read_detail(
                git, boundary, action, ref, other, offset
            ),
        )
    except git_safe.GitError as error:
        return {"status": error.status}


def mount(app, e, auth, config):
    async def view(r, pid, action, repository_id="", ref="", other="", offset=0):
        auth.check(r)
        config()
        try:
            return await query(e, pid, action, repository_id, ref, other, offset)
        except (OSError, ValueError, RuntimeError, IndexError):
            raise HTTPException(
                409, "Git repository or operation unavailable"
            ) from None

    @app.get("/api/git")
    async def listing(r: Request, project_id: str | None = None, offset: int = 0):
        return await view(r, project_id, "list", offset=offset)

    @app.get("/api/git/{repository_id}")
    async def detail(
        repository_id: str,
        r: Request,
        project_id: str | None = None,
        action: str = "status",
        ref: str = "",
        other: str = "",
        offset: int = 0,
    ):
        return await view(r, project_id, action, repository_id, ref, other, offset)


async def monitor(e):
    instance = catalog(e)
    offset = 0
    while True:
        await asyncio.sleep(10)
        try:
            await instance.inventory()
            targets = instance.targets()
            if targets:
                offset %= len(targets)
                for key, repo in targets[offset : offset + 4]:
                    await instance.snapshot(key, repo)
                offset += 4
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            # A temporary monitoring error must not terminate the job scheduler.
            continue

"""Operator-only recovery of filtered source into an inert, detached directory."""

import asyncio
import os
import stat
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import experience, file_view, git_center, git_safe, lab_replay, trees
from . import lab_registry as reg
from .policy import Strict, require

MAX_FILES = 2048
MAX_NODES = 4096
MAX_BYTES = 8 * 1024**2
MAX_COPIES = 12
FOLDER = "history-snapshots"


class Source(Strict):
    event_id: int = Field(gt=0, le=lab_replay.MAX_KEY)
    revision: str = Field(pattern=r"^[a-f0-9]{40}([a-f0-9]{24})?$")


class Preview(Source):
    action: Literal["history_preview"]


class Restore(Source):
    action: Literal["history_restore"]
    digest: reg.Digest
    confirmed: bool


def resolve(e, pid, state, op):
    git = state["git"]
    require(git and git.repo.common == state["root"] / ".git", "no project read grant")
    observed = {"repository": git_center.identify(git.repo.common)}
    event = e.db.execute(
        """SELECT event_id,timestamp,event_type,source,task_id,agent_id,sanitized_payload
           FROM events WHERE project_id=? AND event_id=? AND timestamp<=?""",
        (pid, op.event_id, state["cutoff"]),
    ).fetchone()
    require(event and experience.recorded_at(event["timestamp"]), "no history")
    tasks = lab_replay.scoped_tasks(e, pid, [event], state, observed)
    item = lab_replay.project_event(event, tasks, state, observed)
    require(
        item and item.get("restorable") and item["revision"] == op.revision,
        "unbound event",
    )
    if event["task_id"]:
        task = tasks[event["task_id"]]
        require(
            task["status"] == "APPLIED" and task.get("paths") is not None,
            "invalid task",
        )
        return tuple(task["paths"])
    return ()


def read_tree(state, pid, revision, paths, limit):
    git = state["git"]
    require(git.git("cat-file", "-t", revision) == b"commit\n", "not commit")
    records = git.git("ls-tree", "-rlz", "--full-tree", revision).split(b"\0")
    require(records.pop() == b"", "invalid listing")
    batch = []
    size = 0
    for row in records:
        meta, raw = row.split(b"\t", 1)
        mode, kind, oid, n = meta.decode("ascii").split()
        try:
            path = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if (
            kind != "blob"
            or mode != "100644"
            or int(n) > 1024**2
            or not experience.allowed_path(path, state["root"], state["project"], pid)
            or any(part.startswith(".") for part in path.split("/"))
            or len(path.split("/")) > 24
            or (paths and not trees.subset({path: True}, paths))
        ):
            continue
        size += int(n)
        require(
            git_safe.HASH.fullmatch(oid) and len(batch) < MAX_FILES and size <= limit,
            "tree exceeds limit",
        )
        batch.append((path, oid, int(n)))
    require(batch, "empty selection")
    raw = git.git(
        "cat-file",
        "--batch",
        data=b"".join(oid.encode() + b"\n" for _, oid, _ in batch),
        limit=size + 128 * len(batch),
    )
    pos = 0
    files = {}
    for path, oid, n in batch:
        header = f"{oid} blob {n}\n".encode()
        require(raw.startswith(header, pos), "bad object")
        pos += len(header)
        data = raw[pos : pos + n]
        pos += n
        require(raw[pos : pos + 1] == b"\n" and path not in files, "bad tree")
        pos += 1
        if file_view.text_preview(data, revision)["status"] == "TEXT":
            files[path] = data
    require(files and pos == len(raw), "invalid or empty snapshot")
    return files, len(records) - len(files)


def private(folder):
    st = folder.lstat()
    require(
        folder.resolve(strict=True) == folder
        and stat.S_ISDIR(st.st_mode)
        and st.st_uid == os.getuid()
        and stat.S_IMODE(st.st_mode) == 0o700,
        "unsafe directory",
    )


def verify(directory, expected, folders):
    # Refuse modified, extra or missing entries. Never follow or repair them.
    seen = set()
    for parent in folders:
        here = directory / parent
        private(here)
        for child in here.iterdir():
            rel = child.relative_to(directory)
            if rel in folders:
                continue
            require(rel in expected, "extra entry")
            with os.fdopen(
                os.open(child, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
            ) as f:
                st = os.fstat(f.fileno())
                data = expected[rel]
                require(
                    stat.S_ISREG(st.st_mode)
                    and st.st_nlink == 1
                    and st.st_uid == os.getuid()
                    and stat.S_IMODE(st.st_mode) == 0o600
                    and f.read(len(data) + 1) == data,
                    "changed file",
                )
            seen.add(rel)
    require(seen == expected.keys(), "missing file")


def structure(files, manifest):
    expected = {Path("tree") / path: data for path, data in files.items()}
    expected[Path("manifest.json")] = manifest
    folders = {ancestor for path in expected for ancestor in path.parents}
    require(
        len(folders) + len(expected) <= MAX_NODES and folders.isdisjoint(expected),
        "invalid structure",
    )
    return expected, folders


def stage(root, digest, expected, folders):
    private(root)
    parent = root / FOLDER
    parent.mkdir(0o700, exist_ok=True)
    private(parent)
    dest = parent / digest
    if os.path.lexists(dest):
        verify(dest, expected, folders)
        return None
    for n, _ in enumerate(parent.iterdir(), 1):
        require(n < MAX_COPIES, "private copy limit")
    tmp = tempfile.TemporaryDirectory(dir=parent, prefix=".building-")
    try:
        folder = Path(tmp.name)
        for path in sorted(folders, key=lambda p: len(p.parts)):
            if path.parts:
                (folder / path).mkdir(0o700)
        for rel, data in expected.items():
            with os.fdopen(
                os.open(
                    folder / rel,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                ),
                "wb",
            ) as f:
                f.write(data)
        verify(folder, expected, folders)
        return tmp
    except BaseException:
        tmp.cleanup()
        raise


async def offload(fn, *args):
    # A cancelled HTTP handler must not release the flock or abandon a staged
    # directory while its thread is still running. No publication on cancellation.
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled() and task.exception() is None:
            result = task.result()
            if isinstance(result, tempfile.TemporaryDirectory):
                result.cleanup()
        raise


async def run(e, pid, op, authorize):
    write = isinstance(op, Restore)
    require(not write or op.confirmed, "confirmation required")
    with e.lock("history-restore"):
        config = e.cfg.model_dump()
        ns = reg.scope(e, pid)
        state = experience.request(e, pid, None, 1)
        paths = resolve(e, pid, state, op)

        def recheck():
            authorize()
            experience.require_current(e, pid, state)
            require(
                config == e.cfg.model_dump()
                and ns == reg.scope(e, pid)
                and paths == resolve(e, pid, state, op),
                "binding changed",
            )

        files, omitted = await offload(
            read_tree, state, pid, op.revision, paths, min(e.cfg.bound, MAX_BYTES)
        )
        recheck()
        summary = {
            "event_id": op.event_id,
            "revision": op.revision,
            "files": len(files),
            "bytes": sum(map(len, files.values())),
            "omitted": omitted,
        }
        manifest = reg.encode(
            {
                "schema": 1,
                "scope": ns,
                "profile": state["policy_version"],
                "policy": lab_replay.restore_binding(
                    state["binding"], state["project"]
                ),
                "paths": trees.digest(sorted(paths)),
                **summary,
                "entries": {k: reg.sha(v) for k, v in files.items()},
            }
        )
        expected, folders = structure(files, manifest)
        digest = reg.sha(manifest)
        summary["digest"] = digest
        if not write:
            return summary
        require(op.digest == digest, "preview changed")
        tmp = await offload(stage, e.root, digest, expected, folders)
        try:
            recheck()
            dest = e.root / FOLDER / digest
            if tmp:
                private(dest.parent)
                require(not os.path.lexists(dest), "destination exists")
                os.rename(tmp.name, dest)
            e.emit(
                "HISTORY_COPY_CREATED" if tmp else "HISTORY_COPY_VERIFIED",
                source="control",
                project=pid,
                payload={"event": op.event_id, "files": len(files)},
            )
            return {
                **summary,
                "location": str((dest / "tree").relative_to(e.root)),
                "existing": not tmp,
            }
        finally:
            if tmp:
                tmp.cleanup()

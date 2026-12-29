"""Task-private, immutable redacted output. A receipt proves integrity, never approval."""

import asyncio
import json
import os
import re
import secrets
import sqlite3
import stat
import time
from contextlib import contextmanager, suppress

from . import lab_registry, trees
from .admin import identity
from .events import public
from .policy import require
from .store import FINAL, SUMMARY_BODY

LIMIT = 65536
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
BLOB = re.compile(r"out-([a-f0-9]{64})\.txt")
LEGACY = re.compile(r"check\.log|artifact-(?:0|[1-9]\d{0,2})\.txt")


def _sanitize(value):
    return public(re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", value), LIMIT)


@contextmanager
def _directory(e, i):
    path = e.folder(i)
    e.assert_current()
    root = os.open(e.root, DIR)
    try:
        require(os.path.samestat(os.fstat(root), e._root_identity), "stale state")
        fd = os.open(i, DIR, dir_fd=root)
        try:
            s = os.fstat(fd)
            require(
                s.st_uid == os.getuid() and not s.st_mode & 0o077,
                "unsafe output folder",
            )
            yield fd
            e.assert_current()
            require(os.path.samestat(s, path.lstat()), "changed output folder")
        finally:
            os.close(fd)
    finally:
        os.close(root)


def _read(fd, name):
    before = os.stat(name, dir_fd=fd, follow_symlinks=False)
    require(stat.S_ISREG(before.st_mode), "unsafe output")
    file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    data = lab_registry._regular_bytes(file, LIMIT, allow_empty=True)
    after = os.stat(name, dir_fd=fd, follow_symlinks=False)
    require(
        os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
        "output changed",
    )
    return data, after.st_mtime


def stage(e, i, text):
    """Call under the task lock. Only a committed receipt makes a blob visible."""
    data = _sanitize(text).encode()
    require(len(data) <= LIMIT, "output too large")
    digest = lab_registry.sha(data)
    name = f"out-{digest}.txt"
    with _directory(e, i) as fd:
        try:
            existing, _ = _read(fd, name)
        except FileNotFoundError:
            tmp = ".output-" + secrets.token_hex(16)
            temp = os.open(
                tmp,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=fd,
            )
            try:
                with os.fdopen(temp, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                # The task flock serializes writers. A crash must never leave
                # a second hard link that poisons this digest on every retry.
                os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(tmp, dir_fd=fd)
            os.fsync(fd)
            existing, _ = _read(fd, name)
        require(existing == data, "output collision")
    return {"sha256": digest, "bytes": len(data)}


def manifest(t):
    return {
        "commands": t.get("artifact_count", 0),
        "checks": len(t.get("tests", [])),
        "items": {},
    }


def _seal(t, key, record):
    fields = (
        "project",
        "task_id",
        "root",
        "created",
        "output_binding",
        "history_binding",
        "history_policy",
        "read_pin",
    )
    return trees.digest(["outputs-v1", *[t.get(k) for k in fields], key, record])


def publish(t, blob, *, check, before, code, at, event_id=None):
    """Attach before incrementing artifact_count/appending tests. Copy on write."""
    old = t.get("outputs_v1") if "outputs_v1" in t else manifest(t)
    number = len(t["tests"]) + 1 if check else t.get("artifact_count", 0)
    key = ("t" if check else "c") + str(number)
    require(key not in old["items"], "output already registered")
    record = {
        **blob,
        "base_revision": t["base_revision"],
        "number": number,
        "kind": "check" if check else "command",
        "source": "independent_test" if check else t["owner"],
        "attempt": None if check else len(t["attempts"]),
        "before": before,
        "revision": t.get("result_revision"),
        "exit": code,
        "at": at,
    }
    if event_id is not None:
        require(type(event_id) is int and event_id > 0, "invalid output event")
        record["event_id"] = event_id
    item = {**record, "seal": _seal(t, key, record)}
    t["outputs_v1"] = {**old, "items": {**old["items"], key: item}}


def authorized(e, i):
    e.assert_current()
    t = e.task(i)
    p = e.task_project(t)
    require(
        t["task_id"] == i
        and not e.archived(t["project"])
        and t.get("history_policy") == trees.digest(sorted(p.exclude))
        and (
            (t.get("output_binding") or t.get("history_binding")) == identity(p.root)
            if t.get("output_binding") or t.get("history_binding")
            else t.get("read_pin") and t.get("read_pin") == getattr(p, "pin", None)
        ),
        "output scope changed",
    )
    return t


def _resolve(t, index, check):
    tests = t["tests"]
    if index == -1:
        n = len(tests) if check is None else check
        require(1 <= n <= len(tests), "unknown check")
        key = f"t{n}"
    else:
        require(
            check is None and 0 <= index < t.get("artifact_count", 0), "unknown output"
        )
        key = f"c{index}"
    m = t.get("outputs_v1", manifest(t))
    items = m["items"]
    if key not in items:
        if index == -1:
            # There was only one mutable check.log before the migration.
            # After a downgrade the old writer may have replaced check.log.
            # A gap after the upgrade boundary makes its attribution ambiguous.
            require(
                n == m["checks"]
                and all(f"t{k}" in items for k in range(n + 1, len(tests) + 1)),
                "check not retained",
            )
            return "check.log", None
        require(index < m["commands"], "missing receipt")
        return f"artifact-{index}.txt", None
    record = items[key].copy()
    require(record.pop("seal") == _seal(t, key, record), "invalid receipt")
    if index == -1:
        entry = tests[n - 1]
        require(
            all(entry[k] == record[k] for k in ("at", "exit", "revision")),
            "check mismatch",
        )
    name = f"out-{record['sha256']}.txt"
    require(BLOB.fullmatch(name), "invalid digest")
    return name, record


def linked_record(t, *, command, number):
    """Validate metadata only. Never fetch the file while rendering a list."""
    require(type(number) is int and number >= int(not command), "invalid output number")
    _, record = _resolve(t, number if command else -1, None if command else number)
    require(
        record
        and record.get("kind") == ("command" if command else "check")
        and record.get("number") == number
        and type(record.get("event_id")) is int
        and record["event_id"] > 0,
        "unlinked output",
    )
    return record


def reference(t, record):
    key = ("t" if record["kind"] == "check" else "c") + str(record["number"])
    return trees.digest(["event-output-v1", _seal(t, key, record)])


def read(e, i, index=-1, *, check=None, offset=0, size=8000, expected=None):
    """All offsets are characters in the sanitized text. Verify even unread tails."""
    t = authorized(e, i)
    page = _read_page(e, i, t, index, check, offset, size, expected)
    current = authorized(e, i)
    require(
        _resolve(current, index, check) == _resolve(t, index, check), "output replaced"
    )
    return page


def _read_page(e, i, t, index, check, offset, size, expected):
    """Callers must authorize the exact task and receipt before and after IO."""
    require(t["task_id"] == i and offset >= 0 and 1 <= size <= 8000, "bad page")
    name, record = _resolve(t, index, check)
    if expected is not None:
        require(
            record and record.get("event_id") and reference(t, record) == expected,
            "output changed",
        )
    result = {"output": "", "next_offset": None, "artifact": record}
    cutoff = time.time() - 86400 * e.cfg.log_retention
    if record and record["at"] < cutoff:
        return {**result, "status": "EXPIRED"}
    try:
        with _directory(e, i) as fd:
            data, mtime = _read(fd, name)
        if record:
            require(
                len(data) == record["bytes"]
                and lab_registry.sha(data) == record["sha256"],
                "invalid output",
            )
        elif mtime < cutoff:
            return {**result, "status": "EXPIRED"}
        text = _sanitize(data.decode())
    except FileNotFoundError:
        return {**result, "status": "MISSING"}
    except (OSError, ValueError):
        return {**result, "status": "INVALID"}
    end = offset + size
    return {
        "output": text[offset:end],
        "next_offset": end if end < len(text) else None,
        "artifact": record,
        "status": "VERIFIED" if record else "LEGACY_UNVERIFIED",
    }


def _retained(t, cutoff):
    keep = set()
    for key in t.get("outputs_v1", {}).get("items", {}):
        require(
            re.fullmatch(r"(?:c(?:0|[1-9][0-9]*)|t[1-9][0-9]*)", key),
            "invalid receipt key",
        )
        _, entry = _resolve(
            t,
            int(key[1:]) if key.startswith("c") else -1,
            int(key[1:]) if key.startswith("t") else None,
        )
        if entry["at"] >= cutoff:
            keep.add(entry["sha256"])
    return keep


def collect(e, i):
    """Validate terminal ownership and all receipts before the first deletion."""
    with e.lock(i):
        t = e.task(i)
        if (
            t["task_id"] != i
            or t["status"] not in FINAL | {"COMPLETED"}
            or (t["status"] == "FAILED" and t.get("result_revision"))
        ):
            return
        cutoff = time.time() - 86400 * e.cfg.log_retention
        keep = None
        with _directory(e, i) as fd, os.scandir(fd) as entries:
            for file in entries:
                name = file.name
                blob = BLOB.fullmatch(name)
                if not (
                    blob
                    or LEGACY.fullmatch(name)
                    or re.fullmatch(r"\.output-[0-9a-f]{32}", name)
                ):
                    continue
                s = file.stat(follow_symlinks=False)
                if not (
                    stat.S_ISREG(s.st_mode)
                    and s.st_nlink == 1
                    and s.st_uid == os.getuid()
                    and s.st_mtime < cutoff
                ):
                    continue
                if keep is None:
                    keep = _retained(t, cutoff)
                if blob and blob[1] in keep:
                    continue
                # Receipt verification can take time. Recheck before unlinking.
                current = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if (
                    os.path.samestat(s, current)
                    and s.st_ctime_ns == current.st_ctime_ns
                ):
                    os.unlink(name, dir_fd=fd)


async def sweep(e):
    """Walk stable job ids in bounded pages without retaining a read transaction."""
    last = ""
    end = e.db.execute("SELECT max(id) FROM jobs WHERE typeof(id)='text'").fetchone()[0]
    while end and last < end and not e.closing:
        e.assert_current()
        page = e.db.execute(
            f"""SELECT id,project,{SUMMARY_BODY}
               FROM jobs WHERE id>? AND id<=? ORDER BY id LIMIT 8""",
            (last, end),
        ).fetchall()
        if not page:
            break
        for last, project, raw in page:
            with suppress(
                ValueError, OSError, KeyError, TypeError, IndexError, AttributeError
            ):
                t = json.loads(raw)
                if (
                    not t.get("cleaned")
                    and t["status"] in FINAL | {"COMPLETED"}
                    and t["task_id"] == last
                    and t["project"] == project
                    and re.fullmatch(r"[a-f0-9]{32}", last)
                    # No standalone cross-project locks. collect revalidates
                    # the complete row under the lock before opening files.
                    and str(e.task_project(t).root) == t["root"]
                ):
                    collect(e, last)
        await asyncio.sleep(0)


async def maintain(e):
    while not e.closing:
        try:
            await sweep(e)
        except (sqlite3.OperationalError, OSError):
            # A busy or unavailable store must not cancel worker supervision.
            # Do not retry destructive operations in a tight loop.
            e.output_sweep_status = "DEFERRED"
        else:
            e.output_sweep_status = "SCANNED"
        if not e.daemon:
            return
        await asyncio.sleep(86400)

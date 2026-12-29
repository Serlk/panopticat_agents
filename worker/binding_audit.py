"""Offline inspection of registered cloud pins. Never enroll, rebind or run Git."""

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import platform
import re
import sqlite3
import struct
import sys
from collections import Counter
from contextlib import ExitStack, closing

from . import admin, cloud, policy, registry
from .policy import require
from .store import FINAL, Store


def _btrfs(fd):
    """Linux x86_64 UAPI, linux/btrfs.h. Unknown filesystems fail closed."""
    require(sys.platform == "linux" and platform.machine() == "x86_64", "unsupported")
    info = fcntl.ioctl(fd, 0x8400941F, bytes(1024))  # BTRFS_IOC_FS_INFO
    subvol = fcntl.ioctl(fd, 0x81F8943C, bytes(504))  # BTRFS_IOC_GET_SUBVOL_INFO
    fsid, tree, uuid = info[16:32], subvol[:8], subvol[296:312]
    require(any(fsid) and any(tree) and any(uuid), "missing filesystem identity")
    fn = ctypes.CDLL(None, use_errno=True).name_to_handle_at
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    handle = ctypes.create_string_buffer(8 + 128)
    struct.pack_into("=I", handle, 0, 128)
    mount_id = ctypes.c_int()
    require(fn(fd, b"", handle, ctypes.byref(mount_id), 0x1000) == 0, "no handle")
    size, kind = struct.unpack_from("=Ii", handle)
    require(0 < size <= 128 and kind > 0, "bad handle")
    # mount_id and st_dev can be assigned anew on the next boot.
    return fsid + tree + uuid, handle.raw[: 8 + size]


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def witness(root, pin):
    """Snapshot for comparison only. No raw UUIDs or file handles in output."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY | os.O_CLOEXEC
    with ExitStack() as stack:
        root_fd = os.open(root, flags)
        stack.callback(os.close, root_fd)
        git_fd = os.open(".git", flags, dir_fd=root_fd)
        stack.callback(os.close, git_fd)
        a, b = os.fstat(root_fd), os.fstat(git_fd)
        require(
            a.st_uid == b.st_uid == os.getuid() and a.st_dev == b.st_dev,
            "different owner or mount",
        )
        volume, directory = _btrfs(root_fd)
        other, git = _btrfs(git_fd)
        require(volume == other and directory != git, "ambiguous volume")
        require(
            root.resolve(strict=True) == root
            and os.path.samestat(a, root.lstat())
            and os.path.samestat(b, (root / ".git").lstat())
            and pin
            == {"identity": admin.identity(root), "root_id": f"{a.st_dev}:{a.st_ino}"},
            "changed directory",
        )
        return _digest(
            ["btrfs-v1", str(root), a.st_uid, volume.hex(), directory.hex(), git.hex()]
        )


def _review_pending(e, pid):
    if e.db.execute(
        """
        SELECT 1 FROM units u JOIN jobs j ON j.id=u.task WHERE j.project=?
        UNION ALL
        SELECT 1 FROM remote_inference r LEFT JOIN jobs j ON j.id=r.task
          WHERE r.project=? OR j.project=?
        LIMIT 1""",
        (pid, pid, pid),
    ).fetchone():
        return True
    # Unknown states and write tasks at COMPLETED are not safe to treat as closed.
    cursor = e.db.execute(
        """
        SELECT json_extract(body, '$.status', '$.kind', '$.result_revision')
        FROM (SELECT CASE WHEN json_valid(body) THEN body ELSE '{}' END AS body
              FROM jobs WHERE project=?)""",
        (pid,),
    )
    for row in cursor:
        status, kind, result = json.loads(row[0])
        if status == "COMPLETED" and kind in ("analyze", "research", "plan"):
            continue
        if (
            not isinstance(status, str)
            or status not in FINAL
            or (status == "FAILED" and result)
        ):
            return True
    return False


def inspect_pin(e, pid, raw):
    if pid in e.cfg.allowed_projects:
        return "EXPLICIT_OVERRIDE", None
    if not e.cfg.registered_cloud_providers:
        return "DISABLED", None
    if e.archived(pid):
        return "ARCHIVED", None
    prior = json.loads(raw)
    require(isinstance(prior, dict), "bad pin")
    if "linked" in prior:
        return "LINKED", None
    require(
        set(prior) == {"identity", "root_id"}
        and isinstance(prior["identity"], str)
        and re.fullmatch("[a-f0-9]{20}", prior["identity"])
        and isinstance(prior["root_id"], str)
        and re.fullmatch("[1-9][0-9]{0,19}:[1-9][0-9]{0,19}", prior["root_id"]),
        "invalid pin",
    )
    if os.path.lexists(e.root / ("deny-" + prior["identity"])):
        return "DENIED", None
    require((registry.verify(e, pid) / ".git").is_dir(), "layout changed")
    try:
        root, current = cloud._root(e, pid)
    except ValueError as exc:
        if str(exc) == "DENIED":
            return "DENIED", None
        raise
    require("linked" not in current, "layout changed")
    old_dev, old_ino = map(int, prior["root_id"].split(":"))
    st = root.stat()
    marker = (root / ".git").stat()
    if prior != current:
        reconstructed = hashlib.sha256(
            f"{root}:{old_dev}:{marker.st_ino}".encode()
        ).hexdigest()[:20]
        if (
            st.st_dev == old_dev
            or st.st_dev != marker.st_dev
            or st.st_ino != old_ino
            or reconstructed != prior["identity"]
        ):
            return "IDENTITY_MISMATCH", None
    try:
        stamp = witness(root, current)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return ("CURRENT_NO_WITNESS" if prior == current else "UNVERIFIED"), None
    require(cloud._root(e, pid) == (root, current), "changed pin")
    if prior == current:
        return "CURRENT", stamp
    if _review_pending(e, pid):
        return "DEVICE_CHANGED_PENDING", stamp
    # The old pin lacks a filesystem UUID and handle. A resemblance is NOT proof.
    return "DEVICE_CHANGED_UNPROVEN", stamp


def audit(cfg, *, witnesses=False):
    e = Store(cfg, read_only=True)
    counts, records = Counter(), {}
    with closing(e.db):
        e.db.execute("BEGIN")
        for name, raw in e.db.execute(
            "SELECT id,body FROM provider_state WHERE id GLOB 'cloud-root/*' ORDER BY id"
        ):
            pid = name.removeprefix("cloud-root/")
            try:
                status, stamp = inspect_pin(e, pid, raw)
            except (TypeError, ValueError, RuntimeError, OSError, sqlite3.DataError):
                status, stamp = "UNSAFE_OR_UNAVAILABLE", None
            counts[status] += 1
            if witnesses and stamp:
                records[_digest(["binding", pid])] = {
                    "status": status,
                    "witness": stamp,
                }
        for pid, project in cfg.allowed_projects.items():
            try:
                pinned = project.identity
                same = pinned and admin.identity(project.root) == pinned
                status = (
                    "EXPLICIT_UNPINNED"
                    if not pinned
                    else "EXPLICIT_CURRENT"
                    if same
                    else "EXPLICIT_MISMATCH"
                )
            except (ValueError, RuntimeError, OSError):
                status = "EXPLICIT_UNAVAILABLE"
            counts[status] += 1
            if witnesses and status in ("EXPLICIT_CURRENT", "EXPLICIT_MISMATCH"):
                # The witness measures the observed pair, never consent. Use a
                # separate key from any overlapping inherited default.
                try:
                    root = registry.verify(e, pid)
                    require(project.root == root, "different registration")
                    st = root.stat()
                    current = {
                        "identity": admin.identity(root),
                        "root_id": f"{st.st_dev}:{st.st_ino}",
                    }
                    stamp = witness(root, current)
                    require(
                        project.root == registry.verify(e, pid) == root,
                        "changed registration",
                    )
                except (AttributeError, OSError, RuntimeError, ValueError):
                    continue
                records[_digest(["explicit", pid])] = {
                    "status": status,
                    "witness": stamp,
                }
        e.assert_current()
    return {
        "schema": 1,
        "counts": dict(counts),
        **({"witnesses": records} if witnesses else {}),
    }


def compare(previous, current):
    """Compare evidence only. Absence of either measurement is not a match."""

    def rows(snapshot):
        require(
            isinstance(snapshot, dict)
            and type(snapshot.get("schema")) is int
            and snapshot["schema"] == 1
            and isinstance(snapshot.get("witnesses"), dict),
            "bad snapshot",
        )
        data = snapshot["witnesses"]
        for key, row in data.items():
            require(
                isinstance(key, str)
                and re.fullmatch("[0-9a-f]{64}", key)
                and isinstance(row, dict)
                and isinstance(row.get("witness"), str)
                and re.fullmatch("[0-9a-f]{64}", row["witness"]),
                "bad witness",
            )
        return data

    before, after = rows(previous), rows(current)
    shared = before.keys() & after.keys()
    same = sum(before[key]["witness"] == after[key]["witness"] for key in shared)
    return {
        "same": same,
        "changed": len(shared) - same,
        "only_before": len(before) - len(shared),
        "only_now": len(after) - len(shared),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--compare-stdin",
        action="store_true",
        help="Compare private snapshot on stdin, return counts only",
    )
    output.add_argument(
        "--witnesses", action="store_true", help="Include private comparison hashes"
    )
    args = parser.parse_args()
    try:
        report = audit(policy.load(), witnesses=args.witnesses or args.compare_stdin)
        if args.compare_stdin:
            limit = 4 * 1024**2
            data = sys.stdin.buffer.read(limit + 1)
            require(len(data) <= limit, "oversize snapshot")
            observed = compare(json.loads(data), report)
            report = {
                "schema": report["schema"],
                "counts": report["counts"],
                "comparison": observed,
            }
        print(json.dumps(report, sort_keys=True))
    except (ValueError, RuntimeError, OSError, sqlite3.Error):
        raise SystemExit("Cannot verify local state") from None


if __name__ == "__main__":
    main()

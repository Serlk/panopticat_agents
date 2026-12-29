"""Offline, operator-confirmed relocation of identical project skills. No policy edits."""

import argparse
import ctypes
import difflib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter

from . import (
    atlas,
    context,
    lab_backup,
    profiles,
    registry,
    skill_library,
    skill_release,
)
from . import lab_registry as reg
from .engine import Engine, client_dir
from .events import public
from .policy import Strict, load, require

Scope = Literal["shared", "codex", "kimi"]
DOCUMENT = "SKILL.md"
MARKER = "COMMON.sha256"
LIMIT = 32


class Source(Strict):
    binding: reg.Digest
    directory: int
    document: int


class Plan(Strict):
    version: Literal[1] = 1
    name: profiles.Name
    scope: Scope
    sha256: reg.Digest
    projects: dict[profiles.Name, Source] = Field(min_length=1, max_length=LIMIT)

    def digest(self):
        return reg.sha(reg.encode(self.model_dump()))


def _directory(path):
    info = path.lstat()
    require(
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_mode & 0o022 == 0
        and path.resolve(strict=True) == path,
        "unsafe sharing directory",
    )
    return info


def _sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _path(e, *parts, create=False):
    path = e.root
    for part in parts:
        path = path / part
        if not path.exists() and not path.is_symlink():
            if not create:
                continue
            path.mkdir(mode=0o700)
            _sync(path.parent)
        _directory(path)
    return path


def _publish(source, target, *, exchange=False):
    """Linux renameat2. No overwrite fallback or gap between a body and its pin."""
    require(sys.platform == "linux", "atomic directory exchange needs Linux")
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    require(rename is not None, "renameat2 unavailable")
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    handles = []
    try:
        for folder in (source.parent, target.parent):
            expected = _directory(folder)
            fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
            handles.append(fd)
            require(os.path.samestat(expected, os.fstat(fd)), "parent changed")
        # RENAME_EXCHANGE or RENAME_NOREPLACE
        if rename(
            handles[0],
            os.fsencode(source.name),
            handles[1],
            os.fsencode(target.name),
            2 if exchange else 1,
        ):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        for fd in handles:
            os.fsync(fd)
    finally:
        for fd in handles:
            os.close(fd)


def _write(directory, name, data):
    with (directory / name).open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _sync(directory)


def _project(e, pid, scope, name):
    skill_library.check_policy(e)
    require(registry.permit(e, pid) and not e.archived(pid), "project unavailable")
    version, p = profiles.stored(e, pid)
    require(
        name in getattr(p.skills, scope)
        and name not in p.skill_policy.forbidden
        and p.lifecycle_stage not in ("ARCHIVED", "PAUSED"),
        "inactive skill",
    )
    ns = reg.scope(e, pid)
    grant = e.project(pid)
    binding = reg.sha(
        reg.encode([ns, version, profiles.dump(p), grant.model_dump(mode="json")])
    )
    return binding, ns, p


def _local(e, pid, scope, name):
    return _path(e, "profile-skills", "projects", pid, scope, name)


def _only(directory, filename):
    _directory(directory)
    with os.scandir(directory) as entries:
        first = next(entries, None)
        require(
            first is not None
            and first.name == filename
            and next(entries, None) is None,
            "expected single file",
        )
    f = directory / filename
    raw = context._read_regular(f)
    info = f.lstat()
    require(info.st_uid == os.getuid() and stat.S_ISREG(info.st_mode), "unsafe owner")
    return raw


def _source(directory, binding):
    return Source(
        binding=binding,
        directory=directory.lstat().st_ino,
        document=(directory / DOCUMENT).lstat().st_ino,
    )


def _common(e, plan):
    path = _path(e, "profile-skills", "common", plan.scope, plan.name)
    if path.exists():
        require(
            reg.sha(_only(path, DOCUMENT)) == plan.sha256, "different common version"
        )
        return path
    # Creating a previously missing document must not revive another project's pin.
    projects = _path(e, "profile-skills", "projects")
    for d in projects.iterdir():
        _directory(d)
        marker = (
            _path(e, "profile-skills", "projects", d.name, plan.scope, plan.name)
            / MARKER
        )
        require(not marker.is_symlink() and not marker.exists(), "unresolved pin")
    require(len(plan.projects) >= 2, "need two copies or a verified common version")
    return None


def preview(e, scope, name, projects):
    e.assert_current()
    TypeAdapter(Scope).validate_python(scope)
    TypeAdapter(profiles.Name).validate_python(name)
    require(
        1 <= len(projects) <= LIMIT and len(set(projects)) == len(projects),
        "choose distinct projects",
    )
    sources = {}
    content = None
    for pid in sorted(projects):
        TypeAdapter(profiles.Name).validate_python(pid)
        binding, _, p = _project(e, pid, scope, name)
        entry = context.catalog(e, p).entries[name]
        require(
            entry.origin == "project" and entry.scope == scope,
            "project original required",
        )
        d = _local(e, pid, scope, name)
        raw = _only(d, DOCUMENT)
        require(
            reg.sha(raw) == entry.digest and (content is None or raw == content),
            "different instructions",
        )
        content = raw
        sources[pid] = _source(d, binding)
    plan = Plan(scope=scope, name=name, projects=sources, sha256=reg.sha(content))
    _common(e, plan)
    return plan


def _idle(e, pid, ns):
    require(
        not e.db.execute(
            """SELECT 1 FROM jobs WHERE project=? AND coalesce(json_extract(body,'$.status'),'')
        NOT IN (SELECT value FROM json_each(?)) LIMIT 1""",
            (pid, json.dumps(skill_release.DRAINED)),
        ).fetchone(),
        "drain project first",
    )
    require(
        not e.db.execute(
            """SELECT 1 FROM lab_objects WHERE scope=? AND kind='skill_release'
        AND json_extract(body,'$.status')='ACTIVE' LIMIT 1""",
            (ns,),
        ).fetchone(),
        "active description release",
    )


def _stage(e, plan):
    base = _path(e, "skill-transfers", create=True)
    journal = base / plan.digest()
    if not journal.exists():
        tmp = Path(tempfile.mkdtemp(dir=base))
        for pid in plan.projects:
            marker = tmp / ("p-" + pid)
            marker.mkdir(mode=0o700)
            _write(marker, MARKER, plan.sha256.encode() + b"\n")
        _write(tmp, "plan.json", reg.encode(plan.model_dump()))
        _publish(tmp, journal)
    return journal


def recover(e, digest):
    TypeAdapter(reg.Digest).validate_python(digest)
    journal = _path(e, "skill-transfers", digest)
    raw = context._read_regular(journal / "plan.json")
    require(reg.sha(raw) == digest, "changed transfer record")
    plan = Plan.model_validate_json(raw)
    require(plan.digest() == digest, "unknown transfer")
    return plan


def _pair(e, plan, pid):
    return _local(e, pid, plan.scope, plan.name), _path(
        e, "skill-transfers", plan.digest(), "p-" + pid
    )


def _state(e, plan, pid, *, rollback=False):
    expected = plan.projects[pid]
    binding, ns, p = _project(e, pid, plan.scope, plan.name)
    require(binding == expected.binding, "project binding changed")
    current, saved = _pair(e, plan, pid)
    shared = (current / MARKER).exists()
    original, pin = (saved, current) if shared else (current, saved)
    raw = _only(original, DOCUMENT)
    require(
        reg.sha(raw) == plan.sha256
        and _source(original, binding) == expected
        and _only(pin, MARKER) == plan.sha256.encode() + b"\n",
        "transfer state changed",
    )
    # An owner can withdraw a pin even when the shared file has disappeared.
    if not (rollback and shared):
        entry = context.catalog(e, p).entries[plan.name]
        require(
            entry.scope == plan.scope
            and entry.digest == plan.sha256
            and entry.origin == ("common" if shared else "project"),
            "catalog changed",
        )
    return shared, ns, raw


def status(e, plan):
    result = {}
    for pid in plan.projects:
        try:
            result[pid] = "common" if _state(e, plan, pid)[0] else "project"
        except atlas.ERRORS:
            result[pid] = "unavailable"
    return result


def change(e, plan, confirmation, *, rollback=False, projects=None):
    """The journal is authoritative across process death, even before SQLite commit."""
    require(confirmation == plan.digest(), "confirm exact plan")
    targets = list(plan.projects) if projects is None else projects
    require(
        (rollback or projects is None)
        and targets
        and len(set(targets)) == len(targets)
        and set(targets) <= plan.projects.keys(),
        "invalid selection",
    )
    with e.lock("orchestrator"), e.transaction():
        e.assert_current()
        lab_backup.require_idle(e)
        root = _path(e, "skill-transfers", confirmation)
        if not root.exists():
            require(
                not rollback
                and preview(e, plan.scope, plan.name, list(plan.projects)) == plan,
                "preview changed",
            )
            for pid in targets:
                _idle(e, pid, reg.scope(e, pid))
            _stage(e, plan)
        require(recover(e, confirmation) == plan, "journal mismatch")
        # A previous rename can be visible even when its directory fsync
        # failed. Do not advance to the next step on visibility alone.
        _sync(root.parent)
        _sync(e.root)
        for pid in targets:
            _, ns, raw = _state(e, plan, pid, rollback=rollback)
            _idle(e, pid, ns)
        if not rollback and not _common(e, plan):
            parent = _path(e, "profile-skills", "common", plan.scope, create=True)
            tmp = Path(tempfile.mkdtemp(dir=parent))
            _write(tmp, DOCUMENT, raw)
            _publish(tmp, parent / plan.name)
        if not rollback:
            common = _common(e, plan)
            require(common, "common unavailable")
            for parent in (
                common.parent,
                common.parent.parent,
                common.parent.parent.parent,
            ):
                _sync(parent)
        result = {}
        for pid in targets:
            e.assert_current()
            shared, _, _ = _state(e, plan, pid, rollback=rollback)
            if shared == rollback:
                if not rollback:
                    require(_common(e, plan), "common unavailable")
                _publish(*_pair(e, plan, pid), exchange=True)
            else:
                for path in _pair(e, plan, pid):
                    _sync(path.parent)
            require(_state(e, plan, pid)[0] != rollback, "postcondition failed")
            result[pid] = "project" if rollback else "common"
            key = "skill-transfer/" + confirmation + "/" + pid
            last = e.providers.read(key)
            if shared == rollback or last.get("state", "project") != result[pid]:
                version = last.get("version", 0) + 1
                e.providers.save(key, state=result[pid], version=version)
                e.emit(
                    "SKILL_SHARE_RESTORED" if rollback else "SKILL_SHARED",
                    source="control",
                    project=pid,
                    payload={
                        "digest": plan.sha256,
                        "plan": confirmation,
                        "version": version,
                        "reconciled": shared != rollback,
                    },
                )
        e.assert_current()
        return result


def compare(e, scope, left, first, right, second):
    """Terminal-safe, local review only. No approval or selection changes."""
    texts = []
    TypeAdapter(Scope).validate_python(scope)
    for pid, name in ((left, first), (right, second)):
        TypeAdapter(profiles.Name).validate_python(pid)
        TypeAdapter(profiles.Name).validate_python(name)
        _, _, p = _project(e, pid, scope, name)
        entry = context.catalog(e, p).entries[name]
        _, raw, _ = context._document(e, p, scope, name)
        require(
            entry.scope == scope and reg.sha(raw) == entry.digest, "changed document"
        )
        text = raw.decode()
        require(
            public(text, 16384) == text
            and all(c.isprintable() or c in "\n\r\t" for c in text),
            "unsafe document",
        )
        texts.append(text.splitlines(keepends=True))
    return list(
        difflib.unified_diff(
            *texts, fromfile=left + "/" + first, tofile=right + "/" + second
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Local owner review of identical project skills"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "apply", "diff"):
        cmd = sub.add_parser(action)
        cmd.add_argument("scope", choices=("codex", "kimi", "shared"))
        if action == "diff":
            for arg in ("left", "first", "right", "second"):
                cmd.add_argument(arg)
        else:
            cmd.add_argument("name")
            cmd.add_argument("projects", nargs="+")
    for action in ("status", "resume", "rollback"):
        cmd = sub.add_parser(action)
        cmd.add_argument("digest")
        if action == "rollback":
            cmd.add_argument("projects", nargs="*")
    args = parser.parse_args()
    try:
        require(
            sys.stdin.isatty() and sys.stdout.isatty() and client_dir.get() is None,
            "owner terminal required",
        )
        e = Engine(load(), existing=True)
        e.live_memory_config = True
        e.daemon = True  # Local owner context only. No daemon or provider is started.
        try:
            if args.action == "diff":
                for line in compare(
                    e, args.scope, args.left, args.first, args.right, args.second
                ):
                    print(json.dumps(line, ensure_ascii=False))
                return
            plan = (
                preview(e, args.scope, args.name, args.projects)
                if args.action in ("plan", "apply")
                else recover(e, args.digest)
            )
            print(json.dumps(dict(plan=plan.digest(), **plan.model_dump()), indent=2))
            if args.action == "plan":
                return
            if args.action == "status":
                print(json.dumps(status(e, plan)))
                return
            confirmation = input(
                f"Confirm {args.action} by entering the reviewed plan SHA-256: "
            )
            print(
                json.dumps(
                    change(
                        e,
                        plan,
                        confirmation,
                        rollback=args.action == "rollback",
                        projects=(args.projects or None)
                        if args.action == "rollback"
                        else None,
                    )
                )
            )
        finally:
            e.db.close()
    except atlas.ERRORS + (EOFError, RecursionError) as ex:
        parser.error(
            str(ex)
            if type(ex) is ValueError and str(ex).isprintable() and len(str(ex)) < 70
            else "unable to verify skill transfer"
        )

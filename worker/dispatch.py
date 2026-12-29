"""One-way provider dispatch and publication under the existing task flock."""

import asyncio
import copy
import errno
import math
import os
import tempfile
from contextlib import asynccontextmanager, suppress

from . import routing, runtime, strata_access, trees
from .policy import require
from .store import bounded_writer, sqlite_full
from .usage import PendingMeter


def storage_full(exc):
    return sqlite_full(exc) or (
        isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT)
    )


class Attempt:
    """Trusted state that survives the workspace bridge sanitizing an exception."""

    def __init__(self):
        self.meter = PendingMeter()
        self.workspace_failed = False
        self.refusal = None

    def remember(self, pool, exc):
        from .strata_lease import Unconfirmed

        if isinstance(exc, Unconfirmed):
            return
        # No exception object, traceback, command, or response may outlive the call.
        if isinstance(exc, runtime.Failure) and exc.reason in (
            "quota",
            "auth",
            "rate_limit",
        ):
            until = exc.until
            if (
                type(until) not in (int, float)
                or not 0 < until < 10**12
                or not math.isfinite(until)
            ):
                until = None
            self.refusal = (pool, exc.reason, until)

    def guard(self, command):
        async def execute(cmd):
            require(not self.workspace_failed, "workspace publication failed")
            try:
                return await command(cmd)
            except Exception as exc:
                if storage_full(exc) or (
                    isinstance(exc, runtime.Failure) and exc.reason == "sandbox"
                ):
                    self.workspace_failed = True
                raise

        return execute


class Superseded(RuntimeError):
    """The stored attempt changed. The previous owner must not even save a failure."""


def durable(path, data):
    """Install complete bytes before a transaction can reference this name."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, path)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(out.name)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stage(e, t, files, *, base=False):
    """Produce an unpublished candidate. Never mutate the caller's live revision."""
    if not base or not t.get("read_index"):
        trees.validate(files, routing.execution(e, t).bound, e.task_project(t).exclude)
    raw = trees.pack(files)
    revision = trees.digest(files)
    folder = e.folder(t["task_id"])
    if base:
        durable(folder / "base.json", raw)
    if revision != t.get("result_revision"):
        durable(folder / (revision + ".json"), raw)
    update = {
        "result_revision": revision,
        "tested": None,
        "approval": None,
        "cursor": 0,
        "reviewed": None,
    }
    if base:
        update["base_hash"] = revision
    return update


def install(target, update):
    target.pop("operator_ack", None)
    target.pop("review_python", None)
    target.update(update)


def retire(e, t, previous):
    if previous and previous != t.get("result_revision"):
        # A leftover unreferenced file is safe until workspace retention cleanup.
        with suppress(OSError):
            (e.folder(t["task_id"]) / (previous + ".json")).unlink(missing_ok=True)


def check(e, t, *, active=True, checked_revision=None):
    i = t["task_id"]
    stored = e.get(i)
    if (
        e._dispatch_key(stored) != e._dispatch_key(t)
        or stored["project"] != t["project"]
        or stored.get("result_revision") != t.get("result_revision")
        or stored.get("base_revision") != t.get("base_revision")
    ):
        raise Superseded()
    if not active:
        return
    if e.db.execute("SELECT 1 FROM signals WHERE id=?", (i,)).fetchone():
        raise asyncio.CancelledError
    require(
        t["status"] == "RUNNING"
        and not e.archived(t["project"])
        and not routing.changed(e, t, checked_revision=checked_revision)
        and e.providers.data_allowed(t, t["owner"]),
        "profile changed",
    )


def pin(e, t):
    async def verify():
        current = await asyncio.to_thread(
            strata_access.revision if t.get("read_index") else trees.pinned,
            e.task_project(t),
        )
        require(current == (t["base_revision"], t["branch"]), "base changed")

    return verify


def _prepare_config(git):
    stamp = git.config_identity()
    git.load_config()
    require(stamp == git.config_identity(), "Git configuration changed")
    return stamp


def validation(e, t, *, active=True, pinned=False):
    """Prepare only Git configuration before each BEGIN IMMEDIATE.

    The closures are private to one dispatch boundary. A busy writer repeats
    prepare; no grant, signature or skill bytes survive the wait.
    """
    owner = t["owner"]
    versions = (t.get("profile") or {}).get("skill_versions", {})
    needs_head = active and owner in ("codex", "kimi") and owner in versions
    observed = None

    async def prepare():
        nonlocal observed
        observed = None
        if pinned:
            await pin(e, t)()
        if needs_head:
            from . import memory

            scope, _, git, _ = memory.scope(e, t["project"], False)
            stamp = await memory.bounded_read(_prepare_config, git)
            observed = scope, git, stamp

    def validate():
        nonlocal observed
        revision = None
        if needs_head:
            from . import memory

            require(observed is not None, "missing Git observation")
            scope, git, stamp = observed
            observed = None
            require(
                t["owner"] == owner
                and scope == memory.scope(e, t["project"], False)[0]
                and stamp == git.config_identity(),
                "profile changed",
            )
            # HEAD may advance without a failed BEGIN or a change to the layout.
            # Always ask Git for the live commit, including packed refs/reftable.
            revision = memory.head(git)
            require(
                revision == t["base_revision"] and stamp == git.config_identity(),
                "profile changed",
            )
        check(e, t, active=active, checked_revision=revision)

    return validate, prepare if pinned or needs_head else None


@asynccontextmanager
async def publication(e, t, *, active=True, terminal=False, pinned=False):
    """Retry writer acquisition only. Do not await in the caller's body."""
    candidate = copy.deepcopy(t) if terminal else t.copy()
    previous = t.get("result_revision")
    validate, prepare = validation(e, t, active=active, pinned=pinned)
    async with bounded_writer(e, preflight=prepare):
        validate()
        yield candidate
        e.save(candidate)
    t.clear()
    t.update(candidate)
    retire(e, t, previous)


async def initial(e, t, files, omitted=None):
    update = stage(e, t, files, base=True)
    async with publication(e, t, active=t["status"] == "RUNNING") as candidate:
        install(candidate, update)
        if omitted:
            candidate["omitted"] = omitted
            e.emit(
                "POLICY_WARNING",
                candidate,
                level="warning",
                payload={"reason": "snapshot_filtered", "count": len(omitted)},
            )


async def sending(e, t):
    async with publication(e, t, pinned=bool(t.get("expected_revision"))) as candidate:
        require(e.providers.stopped(t), "active process")
        require(authorized(e, t), "profile changed")
        attempts = t["attempts"]
        require(attempts[-1].get("delivery") == "PREPARED", "already dispatched")
        candidate["attempts"] = [
            *attempts[:-1],
            attempts[-1] | {"delivery": "MAY_HAVE_SENT"},
        ]


def authorized(e, t):
    opt = e.providers.options(t["owner"])
    return (
        opt["enabled"]
        and not opt["paused"]
        and not (t["owner"] == "kimi" and e.options()["pause_kimi"])
    )


def unit_guard(e, t, *, pinned=False):
    validate, prepare = validation(e, t, pinned=pinned)

    def admit():
        validate()
        return authorized(e, t) and t["attempts"][-1].get("delivery") == "MAY_HAVE_SENT"

    return admit, prepare

"""Local hardware admission on Engine slots. No process names or job payloads in telemetry."""

import asyncio
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import psutil

from . import lab_capacity
from .policy import require
from .store import WriterBusy, bounded_writer, immediate_writer, sqlite_full

NODE = "local-cpu"
HOLD = {"GAMING", "RENDERING", "COMPILATION"}
STALE = 30
DEVICE = ContextVar("hardware_request", default=None)


class Busy(ValueError):
    def __init__(self):
        super().__init__("busy")


def check_kind(argv):
    """Classify only the directly configured independent check, never shell text."""
    name = Path(argv[0]).name
    if (
        name == "blender"
        and {"-b", "--background"}.intersection(argv)
        and {"-f", "-a", "--render-frame", "--render-anim"}.intersection(argv)
    ):
        return "RENDERING"
    if (
        name in {"ninja", "make", "gcc", "g++", "clang", "clang++", "rustc"}
        or (name == "cmake" and "--build" in argv)
        or list(argv[:2]) == ["cargo", "build"]
    ):
        return "COMPILATION"
    return "TEST"


def occupied(e, device="CPU"):
    return bool(
        e.db.execute(
            "SELECT 1 FROM lab_workloads WHERE device IN (?, 'HOST') LIMIT 1", (device,)
        ).fetchone()
    )


def training_turn(e):
    """Stop replenishing slots after waiting. Existing workers finish normally."""
    from . import codex_pressure, profiles

    mode, drain = lab_capacity.profile(e)
    if mode not in ("DEVELOPMENT", "AI_TRAINING", "IDLE") or drain:
        return False
    # A missing receipt must still fence training. Avoid starving unrelated
    # CPU workers while the blocked device is being reconciled.
    if e.db.execute("SELECT 1 FROM lab_workloads WHERE state='VERIFYING'").fetchone():
        return False
    cutoff = time.time() - (0 if mode == "AI_TRAINING" else 120)
    rows = e.db.execute(
        """SELECT DISTINCT project FROM lab_runs
        WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES') AND created<=? LIMIT 16""",
        (cutoff,),
    )
    for (pid,) in rows:
        try:
            _, profile = profiles.stored(e, pid)
            if codex_pressure.applied(e) and profile.ram_class == "high":
                continue  # Deferred training must not starve other workers.
            if not e.archived(pid) and profile.lifecycle_stage not in (
                "PAUSED",
                "ARCHIVED",
            ):
                return psutil.virtual_memory().available >= 1024**3
        except (ValueError, KeyError, OSError):
            continue
    return False


def reason(e, device, *, continuing=None):
    from . import codex_pressure

    if (
        device == "NPU"
        and continuing is None
        and codex_pressure.applied(e) == 2
        and codex_pressure.occupied(e)
    ):
        return "busy"
    mode, drain = lab_capacity.profile(e)
    if drain:
        return "draining"
    if mode in {"GAMING", "RENDERING"} or (device == "NPU" and mode == "BATTERY_SAVER"):
        return "reserved"
    if e.db.execute("SELECT 1 FROM lab_workloads WHERE device='HOST'").fetchone():
        return "reserved"
    if e.db.execute("SELECT 1 FROM lab_leases WHERE node=?", (NODE,)).fetchone():
        return "training"
    if training_turn(e):
        return "training"
    if continuing is not None and (
        device != "NPU"
        or continuing not in getattr(e, "workload_tokens", ())
        or not e.db.execute(
            "SELECT 1 FROM lab_workloads WHERE token=? AND lane='device-NPU' AND device='NPU' AND kind='EMBEDDINGS' AND state='ACTIVE'",
            (continuing,),
        ).fetchone()
    ):
        return "lost lease"
    if device == "NPU" and (
        e.db.execute(
            "SELECT 1 FROM lab_workloads WHERE device='NPU' AND token IS NOT ?",
            (continuing,),
        ).fetchone()
        or e.db.execute("SELECT 1 FROM lab_workloads WHERE kind='INFERENCE'").fetchone()
    ):
        return "busy"
    return ""


@contextmanager
def immediate(e):
    try:
        with immediate_writer(e):
            yield
    except WriterBusy as exc:
        raise Busy() from exc


@contextmanager
def _maintenance(e):
    """Only idempotent cleanup and heartbeats can wait for storage to recover."""
    try:
        with immediate(e):
            yield
    except sqlite3.Error as exc:
        if not sqlite_full(exc):
            raise
        raise Busy() from exc


def claim(
    e, lane, device, kind, owner, *, external_project=None, admission_project=None
):
    """The caller holds the matching kernel lock until cleanup finishes."""
    token = uuid.uuid4().hex
    now = time.time()
    with immediate(e) if external_project is None else e.transaction():
        project = external_project or admission_project
        if project is not None:
            from . import codex_pressure

            # Test the idle admission condition under the same writer as
            # the slot insert. Later foreground work can still use free slots.
            if kind == "BENCHMARK" and lab_capacity.blocked(e):
                raise Busy()
            if codex_pressure.external_reason(e, project):
                raise Busy()
        if (
            reason(e, device)
            or (kind == "INFERENCE" and reason(e, "NPU"))
            or e.db.execute(
                "SELECT 1 FROM lab_workloads WHERE lane=? OR owner=?", (lane, owner)
            ).fetchone()
        ):
            raise Busy()
        e.db.execute(
            "INSERT INTO lab_workloads VALUES(?,?,?,?,?,?,?,?)",
            (lane, token, device, kind, owner, now, now, "ACTIVE"),
        )
    if not hasattr(e, "workload_tokens"):
        e.workload_tokens = set()
    e.workload_tokens.add(token)
    return token


def reserve(e, kind):
    """Persistent owner reservation for an external activity, never starts a process."""
    require(kind in HOLD, "unknown reservation")
    token = uuid.uuid4().hex
    with e.transaction():
        require(
            not e.db.execute("SELECT 1 FROM lab_leases").fetchone()
            and not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
            and not e.db.execute("SELECT 1 FROM units").fetchone(),
            "busy",
        )
        e.db.execute(
            "INSERT INTO lab_workloads VALUES('external',?,'HOST',?,'operator',?,NULL,'RESERVED')",
            (token, kind, time.time()),
        )
        e.emit("LAB_CAPACITY", source="lab", agent=NODE, payload={"reservation": kind})
    return token


def unreserve(e, token):
    with e.transaction():
        require(
            e.db.execute(
                "DELETE FROM lab_workloads WHERE lane='external' AND token=? AND state='RESERVED'",
                (token,),
            ).rowcount
            == 1,
            "reservation changed",
        )
        e.emit(
            "LAB_CAPACITY",
            source="lab",
            agent=NODE,
            payload={"reservation": "released"},
        )


def _finish(e, token, uncertain, *, npu=False):
    """Called under a writer transaction. Never retire another attempt."""
    row = e.db.execute(
        "SELECT owner,lane,device FROM lab_workloads WHERE token=? AND device!='HOST'",
        (token,),
    ).fetchone()
    if not row or (npu and (row[1], row[2]) != ("device-NPU", "NPU")):
        return
    if (
        uncertain
        or e.db.execute("SELECT 1 FROM units WHERE task=?", (row[0],)).fetchone()
    ):
        e.db.execute(
            "UPDATE lab_workloads SET state='VERIFYING' WHERE token=?", (token,)
        )
    else:
        e.db.execute("DELETE FROM lab_workloads WHERE token=?", (token,))


def release(e, token, *, uncertain=False):
    getattr(e, "workload_tokens", set()).discard(token)
    with immediate_writer(e):
        _finish(e, token, uncertain)


def _finish_npu(e, token, *, uncertain=False):
    """The device flock is held. Contention keeps the SQLite fence in place."""
    getattr(e, "workload_tokens", set()).discard(token)
    try:
        with _maintenance(e):
            _finish(e, token, uncertain, npu=True)
    except Busy:
        # There is only one device lane. Never persist an uncommitted ACK.
        # A different process must still use the ordered drain protocol.
        e.npu_retirement = (token, uncertain)
        return False
    e.npu_retirement = None
    return True


def _retry_npu(e):
    pending = getattr(e, "npu_retirement", None)
    if pending:
        e.assert_current()
        if not _finish_npu(e, pending[0], uncertain=pending[1]):
            raise Busy()


@contextmanager
def worker(e, lane, owner, kind, *, external_project=None, admission_project=None):
    from .runtime import job_context

    token = claim(
        e,
        lane,
        "CPU",
        kind,
        owner,
        external_project=external_project,
        admission_project=admission_project,
    )
    # A transport reservation has no worker job or unit. Never expose its
    # temporary owner as a task ID to command execution or IPC telemetry.
    ctx = (
        None
        if kind in {"STRATA_BRIDGE", "P100_BRIDGE"}
        else job_context.set((e, owner))
    )
    try:
        yield
    finally:
        if ctx is not None:
            job_context.reset(ctx)
        try:
            release(e, token)
        except (WriterBusy, sqlite3.Error) as exc:
            if isinstance(exc, sqlite3.Error) and (
                not sqlite_full(exc) or external_project is not None
            ):
                raise
            if external_project is not None:
                # A standalone inference CLI has no monitor. Keep its blocking
                # cleanup and subsequent grant recheck under the original lock.
                with e.transaction():
                    _finish(e, token, False)
            else:
                # The durable row fences reuse, training and backup. Drop
                # heartbeats and advertise the unfinished cleanup locally.
                if not hasattr(e, "cpu_retirements"):
                    e.cpu_retirements = {}
                e.cpu_retirements[lane] = token


def _finish_cpu(e, lane, token):
    if e.db.execute(
        "SELECT 1 FROM lab_workloads WHERE device='CPU' AND lane=? AND token=?",
        (lane, token),
    ).fetchone():
        _finish(e, token, False)


def reconcile_benchmark(e, owner):
    """Standalone replay recovery while the caller owns the specific trial lock."""
    row = e.db.execute(
        """SELECT token FROM lab_workloads WHERE device='CPU' AND
                 lane='slot-0' AND owner=? AND kind='BENCHMARK'""",
        (owner,),
    ).fetchone()
    if not row:
        return
    with e.lock("slot-0"), e.transaction():
        e.assert_current()
        require(
            not e.db.execute("SELECT 1 FROM units WHERE task=?", (owner,)).fetchone(),
            "reconcile residual units first",
        )
        _finish_cpu(e, "slot-0", row[0])


async def confirm_cpu(e, owner):
    """Callers publishing a trial or checkpoint require successful cleanup."""
    row = e.db.execute(
        "SELECT lane,token FROM lab_workloads WHERE device='CPU' AND owner=?",
        (owner,),
    ).fetchone()
    if row:
        lane, token = row
        pending = getattr(e, "cpu_retirements", {})
        require(pending.get(lane) == token, "cleanup pending")
        with e.lock(lane):
            async with bounded_writer(e):
                _finish_cpu(e, lane, token)
            del pending[lane]
    require(
        not e.db.execute(
            "SELECT 1 FROM lab_workloads WHERE owner=? UNION ALL SELECT 1 FROM units WHERE task=? LIMIT 1",
            (owner, owner),
        ).fetchone(),
        "cleanup pending",
    )


def retry_cpu(e):
    """Retire only our own exact slot under its lock, never an old owner's successor."""
    pending = getattr(e, "cpu_retirements", {})
    if not pending:
        return
    e.assert_current()
    for lane, token in list(pending.items()):
        try:
            with e.lock(lane), _maintenance(e):
                _finish_cpu(e, lane, token)
            del pending[lane]
        except ValueError:
            continue


@contextmanager
def npu_lock(e):
    from contextlib import ExitStack

    with ExitStack() as stack:
        try:
            stack.enter_context(e.lock("device-NPU"))
        except ValueError:
            raise Busy() from None
        yield


async def accelerated(e, operation, payload):
    # This is the same lock used during crash reconciliation. SQLite also
    # fences attempts that survived the death of a socket client.
    with npu_lock(e):
        # A standalone client may have no monitor loop.
        _retry_npu(e)
        token = claim(e, "device-NPU", "NPU", "EMBEDDINGS", uuid.uuid4().hex)
        state = {"pending": False, "token": token}
        context = DEVICE.set(state)
        try:
            return await operation(payload)
        finally:
            DEVICE.reset(context)
            _finish_npu(e, token, uncertain=state["pending"])


def sent(pending):
    state = DEVICE.get()
    if state is not None:
        state["pending"] = pending
        if pending:
            # Remain distinguishable from a pre-send refusal even if a reply
            # was received but its vectors subsequently failed validation.
            state["dispatched"] = True


def heartbeat(e):
    tokens = getattr(e, "workload_tokens", set())
    if tokens:
        try:
            with _maintenance(e):
                e.db.executemany(
                    "UPDATE lab_workloads SET heartbeat=? WHERE token=? AND state='ACTIVE'",
                    [(time.time(), token) for token in tokens],
                )
        except Busy:
            # Missing one beat cannot revoke the owner's file lock.
            return


async def inactive(unit, *, system=False):
    """Fixed names or generated sandbox units only, no action on a user application."""
    if system:
        require(unit == "panopticat-npu.service", "unknown encoder")
    elif not re.fullmatch(r"kimi-worker-[a-f0-9]{32}\.service", unit):
        return False
    try:
        p = await asyncio.create_subprocess_exec(
            "/usr/bin/systemctl",
            "--system" if system else "--user",
            "show",
            "--property=ActiveState",
            "--value",
            unit,
            stdout=-1,
            stderr=-3,
        )
        try:
            state = (await asyncio.wait_for(p.communicate(), 2))[0].strip()
        finally:
            if p.returncode is None:
                p.kill()
                await p.wait()
        return state in (b"inactive", b"failed") and p.returncode == 0
    except (OSError, TimeoutError):
        return False


async def units_idle(e, owner):
    for (name,) in e.db.execute(
        "SELECT unit FROM units WHERE task=?", (owner,)
    ).fetchall():
        if not await inactive(name):
            return False
        try:
            with _maintenance(e):
                e.db.execute("DELETE FROM units WHERE unit=? AND task=?", (name, owner))
        except Busy:
            return False
    return not e.db.execute("SELECT 1 FROM units WHERE task=?", (owner,)).fetchone()


async def encoder_drained(e):
    """An idle sample can miss a queued socket activation. Require an ordered ACK."""
    from . import local_order

    if time.monotonic() < getattr(e, "encoder_retry", 0):
        return False
    e.encoder_retry = time.monotonic() + 30
    if not await inactive("panopticat-npu.service", system=True):
        return False
    nonce = uuid.uuid4().hex
    try:
        async with asyncio.timeout(3):
            reply = await local_order.exchange({"op": "barrier-v1", "nonce": nonce})
        if reply == {"idle": nonce}:
            e.encoder_retry = 0
            return True
    except (TimeoutError, ValueError, OSError, asyncio.IncompleteReadError):
        pass
    return False


async def reconcile(e, *, startup=False):
    retry_cpu(e)
    if getattr(e, "npu_retirement", None):
        try:
            with npu_lock(e):
                _retry_npu(e)
        except Busy:
            pass
    rows = e.db.execute(
        """SELECT lane,token,device,owner FROM lab_workloads WHERE device!='HOST'
        AND (state='VERIFYING' OR heartbeat<? OR ?) LIMIT 128""",
        (time.time() - STALE, int(startup)),
    ).fetchall()
    for lane, token, device, owner in rows:
        if not (
            (device == "CPU" and re.fullmatch(r"slot-[0-9]+", lane))
            or (device == "NPU" and lane == "device-NPU")
        ):
            continue
        try:
            with e.lock(lane):
                # Another attempt may have taken this lane since the scan.
                if not e.db.execute(
                    "SELECT 1 FROM lab_workloads WHERE lane=? AND token=? AND device=? AND owner=?",
                    (lane, token, device, owner),
                ).fetchone():
                    continue
                if device == "NPU" and (
                    getattr(e, "npu_retirement", None) or not await encoder_drained(e)
                ):
                    continue
                if not await units_idle(e, owner):
                    continue
                if device == "NPU":
                    _finish_npu(e, token)
                else:
                    with _maintenance(e):
                        _finish(e, token, False)
                    getattr(e, "workload_tokens", set()).discard(token)
        except ValueError:
            continue


def projection(e, pid):
    now = time.time()
    rows = []
    pending = getattr(e, "npu_retirement", None)
    retiring = getattr(e, "cpu_retirements", {}).values()
    records = e.db.execute("""SELECT device,kind,state,acquired,heartbeat,token FROM lab_workloads
        ORDER BY acquired LIMIT 64""")
    for row in records:
        device, kind, state, started, beat, token = row
        if (pending and token == pending[0] and device == "NPU") or (
            device == "CPU" and token in retiring
        ):
            state = "VERIFYING"
        if state == "ACTIVE" and not 0 <= now - beat <= STALE:
            state = "STALE"
        rows.append(
            {
                "device": device,
                "kind": kind,
                "state": state,
                "since": started,
                "heartbeat": beat,
            }
        )
    training = None
    for run, start, beat, project in e.db.execute(
        """SELECT l.run,l.acquired,l.heartbeat,r.project
        FROM lab_leases l LEFT JOIN lab_runs r ON r.id=l.run WHERE l.node=?""",
        (NODE,),
    ):
        if pid and project == pid:
            training = run
        verifying = getattr(e, "training_retirement", None) == (run, start)
        rows.append(
            {
                "device": "CPU",
                "kind": "TRAINING",
                "state": "VERIFYING"
                if verifying
                else "ACTIVE"
                if 0 <= now - beat <= STALE
                else "STALE",
                "since": start,
                "heartbeat": beat,
            }
        )
    return training, rows

"""Non-agent workloads on Engine.start/schedule, using its fairness, slots and offline runtime."""

import asyncio
import json
import math
import os
import platform
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import lab_capacity, lab_lora, lab_workloads, profiles, routing, runtime
from . import lab_registry as reg
from .policy import ROOT, Strict, load, require
from .store import WriterBusy, bounded_writer

CPU = "local-cpu"
WORKER = ROOT / "worker/lab_cpu.py"
END = {"FAILED", "CANCELLED", "COMPLETED"}
ACTIVE = {"RUNNING", "CHECKPOINTING", "EVALUATING", "VALIDATING"}
PENDING = {"QUEUED", "WAITING_FOR_RESOURCES"}


class AdmissionStopped(Exception):
    """The owner requested a stop while waiting for the unit reservation."""


class TrainingInputs(Strict):
    dataset: reg.ID
    version: reg.Version
    digest: reg.Digest
    method: Literal["linear", "rerank", "lora", "dpo", "distillation"]
    adapter: lab_lora.Config | None = None
    epochs: int = Field(ge=1, le=30)
    seed: int = Field(ge=0, le=2147483647)

    def inputs(self):
        return self.model_dump(
            include=set(TrainingInputs.model_fields), exclude_none=True
        )


class Start(TrainingInputs):
    action: Literal["start"]
    guard: Literal["receipt-v1"] | None = None
    confirmed: bool
    request_id: str = Field(pattern="^[0-9a-f]{32}$")


class Acknowledge(Strict):
    id: str = Field(pattern="^[0-9a-f]{32}$")


# Both sides are encoded by SQLite. The index's implicit rowid breaks
# ties and follows insertion order even when the wall clock moves back.
PREVIOUS_START = f"""SELECT id,status,created,request,body FROM lab_runs
 WHERE scope=? AND {reg.TRAINING_INPUTS}=
 (SELECT {reg.TRAINING_INPUTS} FROM (SELECT ? AS body))
 ORDER BY rowid DESC LIMIT 1"""


def _receipt(row):
    i, state, created = row[:3]
    require(
        re.fullmatch("[0-9a-f]{32}", i)
        and state in END | ACTIVE | PENDING | {"CREATED", "PAUSED"}
        and math.isfinite(created),
        "invalid training receipt",
    )
    return {"id": i, "status": state, "created": created}


def _signature(inputs, request):
    return reg.sha(
        reg.encode(
            inputs | {"action": "start", "confirmed": True, "request_id": request}
        )
    )


def prepare(e, pid, ns, plan):
    inputs = plan.inputs()
    reg.allowed(e, inputs | {"scope": ns, "project": pid})
    row = e.db.execute(PREVIOUS_START, (ns, reg.encode(inputs).decode())).fetchone()
    previous = None
    if row:
        job = json.loads(row["body"], object_pairs_hook=reg.unique)
        require(
            job["id"] == row["id"]
            and job["scope"] == ns
            and job["project"] == pid
            and job["signature"] == _signature(inputs, row["request"]),
            "inconsistent run",
        )
        previous = _receipt(row)
    # This is an idempotency key, not an access token. The operator must
    # still confirm and the writer rechecks authorization, inputs and grants.
    key = reg.sha(reg.encode(["receipt-v1", ns, inputs, previous and previous["id"]]))[
        :32
    ]
    return {"request_id": key, "previous": previous}


def unread(e, pid, ns):
    rows = e.db.execute(
        """SELECT r.id,r.status,r.created FROM lab_unread_starts AS p
      CROSS JOIN lab_runs AS r ON r.id=p.run AND r.scope=p.scope
      WHERE p.scope=? AND r.project=? ORDER BY p.run LIMIT 11""",
        (ns, pid),
    ).fetchall()
    return {
        "version": 1,
        "pending": [_receipt(row) for row in rows[:10]],
        "more": len(rows) > 10,
    }


async def acknowledge(e, pid, receipt, authorize):
    ns = reg.scope(e, pid)
    async with bounded_writer(e):
        authorize()
        require(
            ns == reg.scope(e, pid)
            and e.db.execute(
                "SELECT 1 FROM lab_runs WHERE id=? AND scope=? AND project=?",
                (receipt.id, ns, pid),
            ).fetchone(),
            "unknown receipt",
        )
        e.db.execute(
            "DELETE FROM lab_unread_starts WHERE scope=? AND run=?", (ns, receipt.id)
        )


class Control(Strict):
    action: Literal["pause", "resume", "cancel"]
    id: str = Field(pattern="^[0-9a-f]{32}$")


class Revoke(Strict):
    action: Literal["revoke"]
    dataset: reg.ID
    version: reg.Version
    digest: reg.Digest


def can_train():
    return (
        all(
            os.access("/usr/bin/" + cmd, os.X_OK)
            for cmd in ("python3", "systemd-run", "bwrap")
        )
        and Path("/run/user", str(os.getuid()), "bus").is_socket()
    )


def environment():
    return reg.sha(
        reg.encode(
            [
                sys.version,
                platform.machine(),
                platform.release(),
                reg.sha(WORKER.read_bytes()),
            ]
        )
    )


def get(e, i):
    row = e.db.execute("SELECT body FROM lab_runs WHERE id=?", (i,)).fetchone()
    require(row, "unknown run")
    return json.loads(row[0])


def save(e, t, state, reason=""):
    t.update(status=state, reason=reason, updated=time.time())
    if state in END:
        t["ended"] = time.time()
    e.db.execute(
        "UPDATE lab_runs SET status=?,body=? WHERE id=?",
        (state, reg.encode(t).decode(), t["id"]),
    )
    e.emit(
        "LAB_TRAINING_JOB",
        {"task_id": t["id"], "project": t["project"]},
        source="lab",
        agent=CPU,
        payload={"status": state, "epoch": t["epoch"]},
    )


def bounds(e, pid):
    version, profile = profiles.stored(e, pid)
    vals = profiles.effective(e, profile)["values"]
    return {
        "version": version,
        "safe": vals["safe"] or e.options()["mode"] == "SAFE",
        "limits": {k: vals[k] for k in e.cfg.resource_limits.__class__.model_fields},
        "timeout": vals["task_timeout_seconds"],
        "max_workers": vals["max_kimi_workers"],
        "tools": [],
    }


def check_capacity(e):
    require(
        e.db.execute(
            "SELECT count(*) FROM lab_runs WHERE status NOT IN ('COMPLETED','FAILED','CANCELLED','PAUSED')"
        ).fetchone()[0]
        < 16,
        "training backlog full",
    )


def launch(e, pid, body):
    with e.transaction():
        result = _enqueue(e, pid, body)
    return _dispatch(e, *result)


class LaunchRefused(ValueError):
    """This attempt was rejected before it could commit a new job."""


class StaleStart(LaunchRefused):
    """No matching request was committed and the observed predecessor changed."""


class LaunchBusy(WriterBusy):
    """The queue writer was unavailable before admission."""


async def request_launch(e, pid, body, authorize):
    scope = reg.scope(e, pid)
    try:
        async with bounded_writer(e):
            authorize()
            try:
                require(reg.scope(e, pid) == scope, "project changed")
                result = _enqueue(e, pid, body)
            except StaleStart:
                raise
            except ValueError as exc:
                raise LaunchRefused() from exc
    except WriterBusy as exc:
        raise LaunchBusy() from exc
    # Dispatch happens after commit. Its errors must never imply rejection.
    return _dispatch(e, *result)


def _dispatch(e, i, created):
    if created and e.daemon:
        e.start(i)
    return i


def _enqueue(e, pid, body):
    require(body.confirmed and can_train(), "confirmation or runtime missing")
    ns = reg.scope(e, pid)
    require((body.method in lab_lora.METHODS) == bool(body.adapter), "invalid adapter")
    signature = _signature(body.inputs(), body.request_id)
    old = e.db.execute(
        "SELECT body FROM lab_runs WHERE scope=? AND request=?",
        (ns, body.request_id),
    ).fetchone()
    if old:
        require(json.loads(old[0])["signature"] == signature, "request conflict")
        return json.loads(old[0])["id"], False
    if body.guard and body.request_id != prepare(e, pid, ns, body)["request_id"]:
        raise StaleStart()
    check_capacity(e)
    i = uuid.uuid4().hex
    t = body.inputs() | {
        "id": i,
        "kind": "TRAINING_JOB",
        "project": pid,
        "scope": ns,
        "signature": signature,
        "node": CPU,
        "epoch": 0,
        "history": [],
        "checkpoint": None,
        "metrics": {},
        "intent": "",
        "created": time.time(),
        "environment": environment(),
        "profile": bounds(e, pid),
        "base_model": "zero-linear-v1",
    }
    lab_lora.check(e, t, pin=True)
    e.db.execute(
        "INSERT INTO lab_runs VALUES(?,?,?,?,?,?,?)",
        (i, ns, pid, body.request_id, "CREATED", t["created"], "{}"),
    )
    if body.guard:
        e.db.execute("INSERT INTO lab_unread_starts(scope,run) VALUES(?,?)", (ns, i))
    save(e, t, "CREATED")
    save(e, t, "QUEUED")
    return i, True


def control(e, pid, req):
    with e.transaction():
        _control(e, pid, req)
    _wake(e, req)


async def request_control(e, pid, req, authorize):
    async with bounded_writer(e):
        authorize()
        _control(e, pid, req)
    _wake(e, req)


def _control(e, pid, req):
    t = get(e, req.id)
    require(t["scope"] == reg.scope(e, pid) and t["project"] == pid, "wrong scope")
    s = t["status"]
    require(s not in END and not t["intent"], "not controllable")
    if req.action == "resume":
        require(s == "PAUSED", "not paused")
        check_capacity(e)
        lab_lora.check(e, t)
        save(e, t, "QUEUED")
    elif s in ACTIVE:
        t["intent"] = req.action
        save(e, t, s, "pending_" + req.action)
    else:
        require(req.action == "cancel" or s in PENDING, "bad state")
        save(e, t, "CANCELLED" if req.action == "cancel" else "PAUSED")


def _wake(e, req):
    if req.action == "resume" and e.daemon and req.id not in e.live:
        e.start(req.id)
    e.event.set()


def audit(e, t):
    lab_lora.check(e, t)
    if getattr(e, "live_memory_config", False):
        require(load().model_dump() == e.cfg.model_dump(), "policy changed")
    if t["method"] not in lab_lora.METHODS:
        require(environment() == t["environment"], "runtime changed")
    if t["status"] in ACTIVE:
        require(
            t["admitted"] == bounds(e, t["project"]), "profile changed during execution"
        )
    require(shutil.disk_usage(e.root).free > 64 * 1024**2, "low disk")


def pending(e):
    if not e.db.execute(
        "SELECT 1 FROM lab_runs WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES') LIMIT 1"
    ).fetchone() or lab_capacity.blocked(e):
        return []
    return [
        {
            "task_id": row[0],
            "project": row[1],
            "kind": "TRAINING_JOB",
            "status": "QUEUED",
            "depends_on": [],
            "priority": -4,
            "created": row[2],
            "profile": json.loads(row[3]),
        }
        for row in e.db.execute(
            """SELECT id,project,created,json_extract(body,'$.profile') FROM lab_runs WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES')
        AND NOT EXISTS(SELECT 1 FROM lab_leases WHERE node=?) ORDER BY created LIMIT 16""",
            (CPU,),
        )
    ]


async def check_orphan(e):
    # A missing heartbeat alone does not release an accelerator or cgroup.
    row = e.db.execute(
        "SELECT run,acquired,heartbeat FROM lab_leases WHERE node=?", (CPU,)
    ).fetchone()
    pending = getattr(e, "training_retirement", None)
    if pending and (not row or tuple(row[:2]) != pending):
        e.training_retirement = pending = None
    if not row or row[0] in e.live or (not pending and row[2] >= time.time() - 30):
        return
    i = row[0]
    try:
        with e.lock(i):
            if await lab_workloads.units_idle(e, i):
                pause_orphan(e, i, row[1])
                e.training_retirement = None
    except ValueError as exc:
        if str(exc) != "busy":
            raise


def pause_orphan(e, i, acquired):
    with lab_workloads.immediate(e):
        if not e.db.execute(
            "SELECT 1 FROM lab_leases WHERE node=? AND run=? AND acquired=?",
            (CPU, i, acquired),
        ).fetchone():
            return
        t = get(e, i)
        if t["status"] in ACTIVE:
            intent = t["intent"]
            t["intent"] = ""
            save(e, t, "CANCELLED" if intent == "cancel" else "PAUSED", "interrupted")
        e.db.execute("DELETE FROM lab_leases WHERE run=?", (i,))
        e.emit(
            "LAB_LEASE_RELEASED",
            source="lab",
            project=t["project"],
            payload={"reconciled": True},
        )


def resume_queue(e):
    if e.daemon and not e.closing:
        for t in pending(e):
            e.start(t["task_id"])


def reconcile(e):
    # ipc.reconcile must have positively stopped previous cgroups first.
    with e.transaction():
        require(
            not e.db.execute(
                "SELECT 1 FROM units u JOIN lab_runs l ON u.task=l.id LIMIT 1"
            ).fetchone(),
            "unreconciled training unit",
        )
        for r in e.db.execute(
            "SELECT body FROM lab_runs WHERE status IN ('VALIDATING','RUNNING','EVALUATING','CHECKPOINTING')"
        ).fetchall():
            t = json.loads(r[0])
            intent = t.pop("intent", "")
            t["intent"] = ""
            save(e, t, "CANCELLED" if intent == "cancel" else "PAUSED", "interrupted")
        e.db.execute("DELETE FROM lab_leases WHERE node=?", (CPU,))
    resume_queue(e)


async def epoch(e, t, rows, prev, admission):
    if t["method"] in lab_lora.METHODS:
        return await lab_lora.epoch(e, t, rows, prev, admission)
    cfg = routing.execution(e, t)
    cfg.resource_limits.memory_mb = min(512, cfg.resource_limits.memory_mb)
    cfg.resource_limits.cpu_percent = min(100, cfg.resource_limits.cpu_percent)
    cfg._tools = ["python3"]
    request = reg.encode(
        dict(
            rows=rows,
            epoch=t["epoch"] + 1,
            epochs=t["epochs"],
            method=t["method"],
            seed=t["seed"],
            **{k: prev.get(k) for k in ("weights", "best", "best_loss", "stale")},
        )
    )
    argv = runtime.base(cfg) + [
        "--ro-bind",
        str(WORKER),
        "/driver.py",
        "/usr/bin/python3",
        "-I",
        "-S",
        "-B",
        "/driver.py",
    ]
    code, out, _ = await runtime.run(
        cfg,
        argv,
        request,
        min(cfg.max_output_size, 65536),
        min(cfg.task_timeout, 20),
        admission=admission,
    )
    if code in (71, 137, -9):
        raise MemoryError
    require(not code, "backend error")
    result = json.loads(out)
    require(
        set(result)
        == {"weights", "best", "best_loss", "stale", "history", "metrics", "final"}
        and type(result["final"]) is bool,
        "bad output",
    )
    for key in ("weights", "best"):
        require(
            len(result[key]) == len(rows[0][2]) + 1
            and all(type(x) in (float, int) and math.isfinite(x) for x in result[key]),
            "invalid coefficients",
        )
    require(
        result["history"]["epoch"] == t["epoch"] + 1
        and all(
            type(v) in (float, int) and math.isfinite(v)
            for k in ("history", "metrics")
            for v in result[k].values()
        ),
        "invalid measurements",
    )
    reg.encode(result)
    return result


def owns(e, i, acquired):
    return (
        e.db.execute(
            "SELECT 1 FROM lab_leases WHERE node=? AND run=? AND acquired=?",
            (CPU, i, acquired),
        ).fetchone()
        is not None
    )


async def persist(e, previous, result, acquired, *, timing):
    # Skip even private staging when a cancellation has already committed.
    if get(e, previous["id"])["intent"] == "cancel":
        async with bounded_writer(e):
            current = get(e, previous["id"])
            require(
                owns(e, previous["id"], acquired)
                and current["status"] == "RUNNING"
                and current["intent"] == "cancel",
                "training attempt changed",
            )
            current["intent"] = ""
            save(e, current, "CANCELLED")
        return False
    # Stage content-addressed blobs only once, outside the SQLite writer.
    t = previous | {
        "epoch": previous["epoch"] + 1,
        "history": [*previous["history"], result["history"]],
        # Separate from driver state, committed atomically with the checkpoint.
        "epoch_timing": {
            **previous.get("epoch_timing", {}),
            str(previous["epoch"] + 1): timing,
        },
    }
    ns = t["scope"]
    t["checkpoint"] = reg.put(
        e.root,
        ns,
        reg.encode(
            {
                "run": t["id"],
                "epoch": t["epoch"],
                "signature": t["signature"],
                "state": result,
            }
        ),
    )
    if result["final"]:
        t["metrics"] = result["metrics"]
        artifact = (
            lab_lora.artifact(t, result)
            if t["method"] in lab_lora.METHODS
            else {"format": "linear-v1", "weights": result["best"]}
        )
        digest = reg.put(e.root, ns, reg.encode(artifact))
    async with bounded_writer(e):
        current = get(e, t["id"])
        require(
            owns(e, t["id"], acquired)
            and current["status"] == "RUNNING"
            and current
            == previous | {key: current[key] for key in ("updated", "reason", "intent")}
            and not e.db.execute(
                "SELECT 1 FROM units WHERE task=?", (t["id"],)
            ).fetchone(),
            "training attempt changed",
        )
        t["intent"] = current["intent"]
        if t["intent"] == "cancel":
            current["intent"] = ""
            save(e, current, "CANCELLED")
            return False
        audit(e, t)
        # Revalidate staged bytes after any wait before publishing a pointer.
        reg.read(e.root, ns, t["checkpoint"])
        if result["final"]:
            reg.read(e.root, ns, digest)
        save(e, t, "CHECKPOINTING")
        if result["final"]:
            save(e, t, "EVALUATING")
            data = reg.allowed(e, t)
            model = {
                "id": t["id"],
                "version": 1,
                "digest": digest,
                "status": "CANDIDATE",
                "dataset": t["dataset"],
                "dataset_version": t["version"],
                "source": t["digest"],
                "architecture": t["method"],
                "format": artifact["format"],
                "parameters": t.get("parameters", len(result["best"])),
                "license": data["license"],
                "metrics": t["metrics"],
                "environment": t["environment"],
                "created": time.time(),
                "runtime": "cpu",
                "deployment": "OFFLINE",
                "safety": "UNREVIEWED",
                "base": t["base_model"],
            }
            if t["method"] == "distillation":
                model["distillation"] = t["adapter"]["distillation"]
            reg.register(e, t["project"], ns, "model", model)
            save(e, t, "COMPLETED")
        else:
            save(e, t, "RUNNING")
        e.db.execute(
            "UPDATE lab_leases SET heartbeat=? WHERE run=?", (time.time(), t["id"])
        )
    return True


def stopping(e, t):
    reservation = lab_capacity.blocked(e)
    return (
        reservation
        or t["intent"]
        or e.options()["paused"]
        or profiles.stored(e, t["project"])[1].lifecycle_stage in ("PAUSED", "ARCHIVED")
    ), reservation


async def prepare_step(e, t, acquired, *, start):
    # Avoid a writer on an ordinary subsequent epoch. Re-read all stop
    # conditions after admission if SQLite made us yield.
    if stopping(e, t)[0] or (start and t["status"] != "RUNNING"):
        async with bounded_writer(e):
            current = get(e, t["id"])
            require(
                owns(e, t["id"], acquired)
                and current
                == t | {key: current[key] for key in ("updated", "reason", "intent")},
                "training attempt changed",
            )
            stop, reservation = stopping(e, current)
            if stop:
                intent = current["intent"]
                current["intent"] = ""
                save(
                    e,
                    current,
                    "CANCELLED" if intent == "cancel" else "PAUSED",
                    reservation,
                )
                return False
            audit(e, t)
            if start and t["status"] != "RUNNING":
                save(e, t, "RUNNING")
    else:
        require(owns(e, t["id"], acquired), "training attempt changed")
        audit(e, t)
    return True


async def execute(e, t, acquired):
    i = t["id"]
    preparing = time.monotonic_ns()
    audit(e, t)
    rows = json.loads(
        await asyncio.to_thread(reg.read, e.root, t["scope"], t["digest"])
    )
    prev = {}
    if t["checkpoint"]:
        cp = json.loads(reg.read(e.root, t["scope"], t["checkpoint"]))
        require(
            cp["run"] == i
            and cp["signature"] == t["signature"]
            and cp["epoch"] == t["epoch"],
            "checkpoint invalid",
        )
        prev = cp["state"]
    while True:
        t = get(e, i)
        if t["method"] in lab_lora.METHODS:
            if not await prepare_step(e, t, acquired, start=False):
                return
            await lab_lora.prepare(e, t)
            fresh = get(e, i)
            require(
                fresh["binding"] == t["binding"]
                and fresh["checkpoint"] == t["checkpoint"],
                "job changed",
            )
            t = fresh
        if not await prepare_step(e, t, acquired, start=True):
            return

        def recheck(t=t):
            current = get(e, i)
            require(
                owns(e, i, acquired)
                and current["status"] == "RUNNING"
                and current
                == t | {key: current[key] for key in ("updated", "reason", "intent")}
                and not e.db.execute(
                    "SELECT 1 FROM units WHERE task=?", (i,)
                ).fetchone(),
                "training attempt changed",
            )
            if stopping(e, current)[0]:
                raise AdmissionStopped()
            audit(e, current)
            return True

        started = time.monotonic_ns()
        result = await epoch(e, t, rows, prev, recheck)
        timing = {
            "prep_ns": started - preparing,
            "call_ns": time.monotonic_ns() - started,
        }
        if not await persist(e, t, result, acquired, timing=timing) or result["final"]:
            return
        prev = result
        preparing = time.monotonic_ns()


def finish(e, i, acquired, failure):
    """Commit a stop and release together, or retain the durable recovery fence."""
    try:
        with lab_workloads.immediate(e):
            if acquired is not None and not owns(e, i, acquired):
                return
            t = get(e, i)
            if acquired is None and t["status"] not in PENDING:
                return
            unit = e.db.execute("SELECT 1 FROM units WHERE task=?", (i,)).fetchone()
            if failure and t["status"] not in END:
                if t.get("intent") == "cancel":
                    t["intent"] = ""
                    save(e, t, "CANCELLED")
                elif failure == "busy" and t["status"] in PENDING:
                    if t["status"] != "WAITING_FOR_RESOURCES":
                        save(e, t, "WAITING_FOR_RESOURCES")
                elif failure == "interrupted":
                    t["intent"] = ""
                    save(e, t, "PAUSED", "interrupted")
                else:
                    save(e, t, "FAILED", "awaiting_unit_stop" if unit else failure)
            if acquired is not None and not unit:
                e.db.execute(
                    "DELETE FROM lab_leases WHERE node=? AND run=? AND acquired=?",
                    (CPU, i, acquired),
                )
    except lab_workloads.Busy:
        # A queued job without a lease stays eligible. Never retry an epoch
        # on an unresolved lease. Recovery verifies units and pauses the run.
        if acquired is not None:
            e.training_retirement = (i, acquired)


async def schedule(e, i):
    with e.lock(i):
        t = get(e, i)
        if t["status"] not in PENDING:
            return
        acquired = failure = None
        try:
            audit(e, t)
            choice = routing.ready(e)
            if e.options()["paused"] or not choice or choice[0] != i:
                if t["status"] != "WAITING_FOR_RESOURCES":
                    with lab_workloads.immediate(e):
                        if get(e, i) == t:
                            save(e, t, "WAITING_FOR_RESOURCES")
                return
            original = t.copy()
            options = e.options()
            mode = options["mode"] or e.cfg.default_mode
            t["admitted"] = bounds(e, t["project"])
            if t["admitted"]["safe"] or t["profile"]["safe"]:
                mode = "SAFE"
            with e.slot(
                mode,
                t | {"task_id": i},
            ):
                with lab_workloads.immediate(e):
                    # Another local process can pause, cancel or reconfigure
                    # the job without acquiring this scheduler's task lock.
                    if get(e, i) != original:
                        return
                    require(
                        e.options() == options
                        and not options["paused"]
                        and not lab_capacity.blocked(e)
                        and t["admitted"] == bounds(e, t["project"]),
                        "busy",
                    )
                    audit(e, t)
                    stamp = time.time()
                    e.db.execute(
                        "INSERT INTO lab_leases VALUES(?,?,?,?)",
                        (CPU, i, stamp, stamp),
                    )
                    e.db.execute(
                        "INSERT OR REPLACE INTO admissions VALUES(?,?)",
                        (t["project"], choice[1]),
                    )
                    t.setdefault("started", time.time())
                    save(e, t, "VALIDATING")
                acquired = stamp
                token = runtime.job_context.set((e, i))
                try:
                    async with asyncio.timeout(
                        min(300, routing.execution(e, t).task_timeout)
                    ):
                        await execute(e, t, acquired)
                finally:
                    runtime.job_context.reset(token)
        except asyncio.CancelledError:
            failure = "interrupted"
            raise
        except (WriterBusy, AdmissionStopped):
            failure = "interrupted" if acquired is not None else "busy"
        except Exception as exc:  # noqa: BLE001 - close a lease on unexpected driver errors
            if str(exc) == "busy" and acquired is None:
                failure = "busy"
            elif isinstance(exc, TimeoutError):
                failure = "timeout"
            elif isinstance(exc, MemoryError):
                failure = "memory_or_kill"
            else:
                failure = "validation_or_runtime"
        finally:
            if acquired is not None or failure:
                finish(e, i, acquired, failure)

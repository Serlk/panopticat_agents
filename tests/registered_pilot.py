"""Owner-only entry inside the existing offline MCP replay unit."""

import asyncio
import json
import re
import sqlite3
import subprocess
import sys

from worker import (
    embedding_profiles,
    lab_capacity,
    lab_workloads,
    local_order,
    policy,
    profiles,
    registry,
)
from worker import mcp_experiment as trial
from worker.engine import Engine
from worker.policy import require
from worker.store import Store


def device_guard(e):
    require(
        e.cfg.local_order
        and local_order.present()
        and embedding_profiles.compatible(e),
        "device unavailable",
    )
    for field, value in (
        ("MemoryMax", "1800000000"),
        ("MemorySwapMax", "0"),
        ("PrivateNetwork", "yes"),
    ):
        result = subprocess.run(
            [
                "/usr/bin/systemctl",
                "show",
                "panopticat-npu.service",
                "-p",
                field,
                "--value",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        require(
            not result.returncode and result.stdout.strip() == value.encode(),
            "unsafe device",
        )


def open_existing(task):
    cfg = policy.load()
    reader = Store(cfg, read_only=True)
    try:
        pid = reader.get(task)["project"]
        root = registry.verify(reader, pid)
    finally:
        reader.db.close()
    return Engine(cfg, root, existing=True)


def capture(e, task, backend, digest):
    e.assert_current()
    t = e.get(task)
    pid = t["project"]
    bound, cleaned = trial.binding(e, pid, task, t["rag_proposal"])
    rows = trial.rows(e, bound, backend)
    chain, historical = trial.verify(e.root, bound, backend, rows)
    require(not historical and chain and chain[0]["digest"] == digest, "wrong plan")
    return bound, cleaned, rows, chain


async def run(e, task, backend, digest, measure, config):
    """No daemon, model request, user repository snapshot or report import."""
    with e.lock("lab-measurement", shared=True), e.lock("trial-" + digest):
        bound, cleaned, before, chain = capture(e, task, backend, digest)
        pid = bound["project"]
        plan = chain[0]["protocol"]

        def update(status, **data):
            nonlocal before
            obj = trial.prepare(e.root, bound, backend, chain, status, **data)
            if status in ("STARTED", "RECORDED"):
                require(
                    not cleaned and trial.protocol(backend) == plan, "stale protocol"
                )
            trial.verify(
                e.root,
                bound,
                backend,
                before + [(obj["version"], obj["digest"], trial.reg.encode(obj))],
            )
            with e.transaction():
                config()
                current = trial.binding(e, pid, task, bound["proposal"])
                require(current == (bound, cleaned), "scope changed")
                trial.append(e, bound, backend, before, obj)
            chain.append(obj)
            before = trial.rows(e, bound, backend)

        status = chain[-1]["status"]
        if status == "RECORDED":
            config()
            return chain[-1]
        # A standalone process can die between acquiring the CPU lease and
        # committing STARTED. Bind the owner to this one private plan only.
        owner = trial.reg.sha(trial.reg.encode(["mcp-trial-owner-v1", digest]))[:32]
        config()
        lab_workloads.reconcile_benchmark(e, owner)
        if status == "STARTED":
            # Exclusive lock acquired, so the former run is no longer live.
            update("INTERRUPTED")
            raise ValueError("previous attempt interrupted")
        require(
            status == "READY" and not cleaned and trial.protocol(backend) == plan,
            "plan unavailable",
        )
        if backend == "npu":
            device_guard(e)
        safe = (
            e.options()["mode"] == "SAFE"
            or profiles.effective(e, profiles.stored(e, pid)[1])["values"]["safe"]
        )
        try:
            with (
                e.lock("capacity", shared=not safe),
                e.lock("slot-0"),
                e.lock(f"project-{pid}-0"),
            ):
                require(not lab_capacity.blocked(e), "reserved")
                with lab_workloads.worker(
                    e, "slot-0", owner, "BENCHMARK", external_project=pid
                ):
                    update("STARTED")

                    async def beat():
                        while True:
                            await asyncio.sleep(10)
                            lab_workloads.heartbeat(e)

                    heartbeat = asyncio.create_task(beat())
                    try:
                        async with asyncio.timeout(plan["limits"]["runtime_seconds"]):
                            report = await measure(plan["identity"])
                    finally:
                        heartbeat.cancel()
                        await asyncio.gather(heartbeat, return_exceptions=True)
            await lab_workloads.confirm_cpu(e, owner)
            decision = trial.recount(report, plan)
            update("RECORDED", aggregate=report, decision=decision)
        except BaseException:
            if not e.db.in_transaction and chain[-1]["status"] == "STARTED":
                update("INTERRUPTED")
            raise
    return chain[-1]


async def registered(args, cg, measure):
    task, digest = args.registered
    try:
        require(
            re.fullmatch("[a-f0-9]{32}", task) and re.fullmatch("[a-f0-9]{64}", digest),
            "invalid plan",
        )
        engine = open_existing(task)
        try:

            def config():
                require(policy.load() == engine.cfg, "configuration changed")

            row = await run(
                engine,
                task,
                "npu" if args.local_npu else "cpu",
                digest,
                lambda identity: measure(args, cg, identity),
                config,
            )
            print(
                json.dumps(
                    {
                        key: row[key]
                        for key in ("status", "plan", "digest", "decision", "aggregate")
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        finally:
            engine.db.close()
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        sqlite3.Error,
        OSError,
        TimeoutError,
        subprocess.TimeoutExpired,
        OverflowError,
        IndexError,
    ):
        print("REGISTERED_EXPERIMENT_UNAVAILABLE", file=sys.stderr)
        raise SystemExit(1) from None

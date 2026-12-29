"""Owner-only prospective comparison of an immutable LoRA artifact and its base."""

import argparse
import asyncio
import base64
import json
import math
import struct
import time
from pathlib import Path

from pydantic import Field

from . import adapter_data as controls
from . import (
    lab_capacity,
    lab_jobs,
    lab_lora,
    lab_trials,
    lab_workloads,
    profiles,
    routing,
    runtime,
)
from . import lab_lora_data as data
from . import lab_lora_env as env
from . import lab_registry as reg
from .policy import Strict, require

KIND = "adapter_trial"
REPORT = "adapter_report"
PROTOCOL = "gpt2-greedy-v1"
DRIVER = Path(__file__).with_name("adapter_score.py")
LIMIT = 16384
GATE = {
    "min_groups": 30,
    "policy": "more_exact_than_base_no_regressions_match_repeat_and_no_higher_nll",
}
ERRORS = (
    ValueError,
    TypeError,
    OSError,
    KeyError,
    IndexError,
    RecursionError,
    OverflowError,
)


class Arm(Strict):
    nll: float = Field(ge=0, allow_inf_nan=False)
    correct: int = Field(ge=0)
    greedy_correct: int = Field(ge=0)
    exact: int = Field(ge=0)
    greedy_ns: int = Field(gt=0, le=10**12)


class Sample(Strict):
    baseline: Arm
    candidate: Arm
    repeat_exact: int = Field(ge=0)
    wins: int = Field(ge=0)
    regressions: int = Field(ge=0)
    cpu_ns: int = Field(gt=0, le=10**12)
    elapsed_ns: int = Field(gt=0, le=10**12)
    peak_bytes: int | None = Field(gt=0, le=2**53 - 1)
    samples: int = Field(ge=1, le=256)
    tokens: int = Field(ge=1, le=2048)


def check_rule(measured, rows):
    require(
        measured
        == sum(target == [prompt[-1]] * len(target) for _, _, prompt, target in rows),
        "rule mismatch",
    )


def verdict(plan, s):
    a, b = s.baseline, s.candidate
    require(
        s.tokens == plan["tokens"]
        and s.samples == plan["samples"]
        and s.repeat_exact <= s.samples
        and s.wins <= b.exact
        and s.regressions <= a.exact
        and b.exact + s.regressions == a.exact + s.wins <= s.samples
        and a.greedy_ns + b.greedy_ns <= s.elapsed_ns
        and all(
            x.exact <= x.greedy_correct <= s.tokens - (s.samples - x.exact)
            and x.correct <= s.tokens
            for x in (a, b)
        ),
        "inconsistent measurements",
    )
    if plan["groups"] < GATE["min_groups"]:
        return "INCONCLUSIVE"
    if (
        b.exact > a.exact
        and not s.regressions
        and b.exact >= s.repeat_exact
        and b.nll <= a.nll
    ):
        return "MET"
    return "NOT_MET"


def digest(obj):
    return reg.sha(reg.encode(obj))


def algorithm():
    return digest(
        [
            reg.sha(reg.regular(f, 131072))
            for f in (
                DRIVER,
                Path(__file__),
                Path(controls.__file__),
                Path(lab_trials.__file__),
            )
        ]
    )


def rights(e, ns, control):
    meta = controls.Control.model_validate(
        {k: control[k] for k in controls.Control.model_fields}
    )
    base = data.base(e, ns, control["base"])
    controls.authorize(meta, base)
    require(
        control["status"] == "READY"
        and control["method"] == "lora"
        and control["splits"] == {"train": 0, "validation": 0, "test": control["rows"]},
        "invalid grant",
    )
    return base


def inputs(e, pid, ns, model, control):
    e.assert_current()
    require(reg.scope(e, pid) == ns and pid == control["project"], "scope changed")
    t = lab_jobs.get(e, model)
    m = reg.fetch(e, ns, "model", model, 1)
    require(
        t["project"] == pid
        and t["id"] == model == m["id"]
        and t["scope"] == ns
        and t["status"] == "COMPLETED"
        and t["method"] == m["architecture"] == "lora"
        and m["status"] == "CANDIDATE"
        and m["deployment"] == "OFFLINE"
        and m["format"] == lab_lora.FORMAT
        and m["parameters"] == t["parameters"]
        and m["environment"] == t["environment"]
        and m["dataset"] == t["dataset"]
        and m["dataset_version"] == t["version"]
        and m["source"] == t["digest"]
        and m["base"] == t["base_model"]
        and t["adapter"]["base"] == control["base"],
        "wrong adapter",
    )
    b = rights(e, ns, control)
    train = reg.allowed(e, t)
    lab_jobs.audit(e, t)
    require(
        not e.options()["paused"]
        and profiles.stored(e, pid)[1].lifecycle_stage not in ("PAUSED", "ARCHIVED"),
        "paused",
    )
    return t, m, b, train


def identity(e, pid, t, m, b, train, control):
    return {
        "model": m["id"],
        "weights": m["digest"],
        "base": control["base"],
        "architecture": b["architecture"],
        "binding": t["binding"],
        "checkpoint": t["checkpoint"],
        "training": t["digest"],
        "dataset": control["id"],
        "version": control["version"],
        "test_digest": control["digest"],
        "task_spec": control["task_spec_sha256"],
        "inputs": digest([t, m, train, b, control]),
        "environment": t["environment"],
        "limits": lab_jobs.bounds(e, pid),
        "algorithm": algorithm(),
        "driver": reg.sha(reg.regular(DRIVER, 65536)),
    }


def artifact(e, ns, t, m):
    cp = json.loads(reg.read(e.root, ns, t["checkpoint"]), object_pairs_hook=reg.unique)
    require(
        cp["run"] == t["id"]
        and cp["signature"] == t["signature"]
        and cp["epoch"] == t["epoch"]
        and cp["state"]["final"] is True,
        "invalid checkpoint",
    )
    expected = lab_lora.artifact(t, cp["state"])
    require(
        reg.read(e.root, ns, m["digest"]) == reg.encode(expected), "adapter mismatch"
    )
    raw = base64.b64decode(expected["weights"], validate=True)
    require(
        len(raw) == 4 * t["parameters"]
        and all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", raw)),
        "invalid adapter",
    )
    return expected["weights"]


def alive(control, base, train):
    require(
        time.time() < min(x["expires"] for x in (control, base, train)), "expired grant"
    )


def load(e, ns, key):
    return lab_trials.load(e, ns, key, KIND, PROTOCOL, LIMIT)


def receipt(plan, obj):
    return {
        "id": plan["id"],
        "digest": obj["digest"],
        "status": obj["status"],
        **{
            k: plan[k]
            for k in ("samples", "groups", "tokens", "criteria", "registered_at")
        },
        **{
            k: plan["binding"][k]
            for k in (
                "model",
                "weights",
                "base",
                "dataset",
                "version",
                "test_digest",
                "task_spec",
                "algorithm",
            )
        },
    }


def register(e, pid, model, meta, raw):
    require(
        len(raw) <= reg.BOUND
        and reg.sha(raw) == meta.source_sha256
        and meta.project == pid,
        "wrong input",
    )
    with e.lock("lab-measurement", shared=True):
        ns = reg.scope(e, pid)
        b = data.base(e, ns, meta.base.model_dump())
        controls.authorize(meta, b)
        rows = data.pairs(raw, b["architecture"], evaluation_only=True)
        controls.validate(rows, b["architecture"])
        control = meta.model_dump() | {
            "method": "lora",
            "rows": len(rows),
            "status": "READY",
            "reason": "",
            "digest": digest(rows),
            "splits": {"train": 0, "validation": 0, "test": len(rows)},
        }
        key = digest([PROTOCOL, ns, control["digest"]])
        with e.transaction():
            prior, obj = load(e, ns, key)
            control["created"] = prior["registered_at"] if prior else time.time()
            t, m, b, train = inputs(e, pid, ns, model, control)
            artifact(e, ns, t, m)
            if prior:
                require(
                    obj["status"] == "READY"
                    and reg.fetch(e, ns, "dataset", meta.id, meta.version) == control
                    and prior["binding"] == identity(e, pid, t, m, b, train, control)
                    and prior["criteria"] == GATE,
                    "changed plan",
                )
                controls.verify(e, ns, prior)
                return receipt(prior, obj)
            reg.check_version(e, ns, "dataset", meta.id, meta.version)
            claims = controls.reserve(e, ns, control, rows, key)
            plan = {
                "id": key,
                "scope": ns,
                "protocol": PROTOCOL,
                "registered_at": control["created"],
                "binding": identity(e, pid, t, m, b, train, control),
                "claims": claims,
                "criteria": GATE,
                "groups": len({r[1] for r in rows}),
                "samples": len(rows),
                "tokens": sum(len(r[3]) for r in rows),
            }
            require(len(reg.encode(plan)) <= LIMIT, "plan too large")
            require(
                reg.put(e.root, ns, reg.encode(rows)) == control["digest"],
                "control changed",
            )
            reg.register(e, pid, ns, "dataset", control)
            obj = {
                "id": key,
                "version": 1,
                "status": "READY",
                "created": plan["registered_at"],
                "digest": reg.put(e.root, ns, reg.encode(plan)),
            }
            reg.register(e, pid, ns, KIND, obj)
            alive(control, b, train)
            return receipt(plan, obj)


def capture(e, pid, ns, plan):
    b = plan["binding"]
    control = reg.fetch(e, ns, "dataset", b["dataset"], b["version"])
    t, m, base, train = inputs(e, pid, ns, b["model"], control)
    require(
        plan["criteria"] == GATE and b == identity(e, pid, t, m, base, train, control),
        "binding changed",
    )
    controls.verify(e, ns, plan)
    weights = artifact(e, ns, t, m)
    rows = json.loads(reg.read(e.root, ns, control["digest"]))
    controls.validate(rows, base["architecture"])
    require(digest(controls.tags(ns, control, rows)) == plan["claims"], "row mismatch")
    reg.read(e.root, ns, train["digest"])
    alive(control, base, train)
    return t, weights, rows, (control, base, train)


def report(e, ns, plan, obj):
    ref = obj["result"]
    row = reg.fetch(e, ns, REPORT, ref["id"], 1)
    raw = reg.read(e.root, ns, row["digest"])
    saved = json.loads(raw, object_pairs_hook=reg.unique)
    s = Sample.model_validate(saved["measurements"])
    require(
        row["id"] == ref["id"] == plan["id"]
        and row["digest"] == ref["digest"]
        and row["status"]
        == ("HISTORICAL" if obj["status"] == "HISTORICAL" else "RECORDED")
        and saved["plan"] == obj["digest"]
        and saved["scope"] == ns
        and saved["created"] >= plan["registered_at"]
        and saved["outcome"] == verdict(plan, s)
        and plan["criteria"] == GATE
        and saved["sandbox_ns"] >= s.elapsed_ns,
        "invalid trial evidence",
    )
    return saved


async def execute(e, t, weights, rows, admit, driver_digest):
    cfg = routing.execution(e, t)
    cfg._tools = ["python3"]
    cfg.resource_limits.memory_mb = min(1536, cfg.resource_limits.memory_mb)
    cfg.resource_limits.cpu_percent = min(100, cfg.resource_limits.cpu_percent)
    cfg.max_output_size = min(cfg.max_output_size, LIMIT)
    base = reg.path_for(e.root, t["scope"], t["base_model"], create=False)
    driver = reg.regular(DRIVER, 65536)
    require(reg.sha(driver) == driver_digest, "driver changed")
    argv = runtime.base(cfg, python_only=True) + [
        "--ro-bind",
        str(env.RUNTIME / "packages"),
        "/runtime",
        "--ro-bind",
        str(base),
        "/base.safetensors",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "MKL_NUM_THREADS",
        "1",
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "-S",
        "-B",
        "-c",
        driver.decode("utf8"),
    ]
    req = reg.encode(
        {
            "base": t["base_model"],
            "arch": lab_lora.check(e, t),
            "weights": weights,
            "depth": t["adapter"]["last_layers"],
            "rank": t["adapter"]["rank"],
            "pairs": [r[2:] for r in rows],
        }
    )
    require(len(req) <= cfg.bound, "input limit")
    start = time.monotonic_ns()
    code, out, _ = await runtime.run(
        cfg, argv, req, cfg.max_output_size, min(90, cfg.task_timeout), admission=admit
    )
    wall = time.monotonic_ns() - start
    require(code == 0 and len(out) <= cfg.max_output_size, "evaluation failed")
    sample = Sample.model_validate(json.loads(out, object_pairs_hook=reg.unique))
    require(wall >= sample.elapsed_ns, "invalid elapsed time")
    return sample, wall


async def beat(e):
    while True:
        await asyncio.sleep(10)
        lab_workloads.heartbeat(e)


async def run(e, pid, expected):
    require(
        len(expected) == 64 and all(c in "0123456789abcdef" for c in expected),
        "bad receipt",
    )
    with e.lock("lab-measurement", shared=True), e.lock("trial-" + expected):
        e.assert_current()
        ns = reg.scope(e, pid)
        row = e.db.execute(
            "SELECT id FROM lab_objects WHERE scope=? AND kind=? AND digest=?",
            (ns, KIND, expected),
        ).fetchone()
        require(row, "unknown plan")
        key = row[0]
        plan, obj = load(e, ns, key)
        require(
            obj["digest"] == expected and obj["status"] != "HISTORICAL", "wrong receipt"
        )
        owner = digest([PROTOCOL, expected])[:32]
        lab_workloads.reconcile_benchmark(e, owner)
        if obj["status"] == "STARTED":
            with e.transaction():
                lab_trials.transition(e, pid, ns, KIND, obj, "INTERRUPTED")
            raise ValueError("orphaned trial")
        require(obj["status"] in ("READY", "RECORDED"), "consumed")
        t, weights, rows, grants = capture(e, pid, ns, plan)
        if obj["status"] == "RECORDED":
            with e.transaction():
                capture(e, pid, ns, plan)
                saved = report(e, ns, plan, obj)
                check_rule(saved["measurements"]["repeat_exact"], rows)
                alive(*grants)
                return saved

        def recheck(status):
            require(load(e, ns, key) == (plan, status), "changed trial")
            capture(e, pid, ns, plan)

        def reservation():
            require(
                e.db.execute(
                    "SELECT 1 FROM lab_workloads WHERE owner=? AND kind='BENCHMARK' AND state='ACTIVE' AND lane='slot-0'",
                    (owner,),
                ).fetchone()
                and not lab_workloads.reason(e, "CPU")
                and not lab_capacity.blocked(e, benchmark_owner=owner),
                "reservation lost",
            )

        def admit():
            recheck(started)
            reservation()
            return True

        started = None
        try:
            with (
                e.lock("capacity"),
                e.lock("slot-0"),
                e.lock(f"project-{pid}-0"),
                lab_workloads.worker(
                    e, "slot-0", owner, "BENCHMARK", external_project=pid
                ),
            ):
                beat_task = asyncio.create_task(beat(e))
                try:
                    await lab_lora.prepare(e, t)
                    with e.transaction():
                        recheck(obj)
                        reservation()
                        started = lab_trials.transition(
                            e, pid, ns, KIND, obj, "STARTED"
                        )
                        alive(*grants)
                    sample, wall = await execute(
                        e, t, weights, rows, admit, plan["binding"]["driver"]
                    )
                    await lab_lora.prepare(e, t)
                finally:
                    beat_task.cancel()
                    await asyncio.gather(beat_task, return_exceptions=True)
            await lab_workloads.confirm_cpu(e, owner)
            check_rule(sample.repeat_exact, rows)
            result = {
                "plan": expected,
                "scope": ns,
                "created": time.time(),
                "measurements": sample.model_dump(),
                "sandbox_ns": wall,
                "outcome": verdict(plan, sample),
            }
            with e.transaction():
                recheck(started)
                ref = {"id": key, "digest": reg.put(e.root, ns, reg.encode(result))}
                reg.register(
                    e, pid, ns, REPORT, ref | {"version": 1, "status": "RECORDED"}
                )
                done = lab_trials.transition(e, pid, ns, KIND, started, "RECORDED", ref)
                require(report(e, ns, plan, done) == result, "bad evidence")
                alive(*grants)
            return result
        except BaseException:
            if started and not e.db.in_transaction:
                with e.transaction():
                    _, latest = load(e, ns, key)
                    if latest == started:
                        lab_trials.transition(e, pid, ns, KIND, started, "INTERRUPTED")
            raise


def inspect_trial(e, pid, ns, key, *, full=False):
    """Check archived evidence without scoring, granting rights or reopening a plan."""
    plan, obj = load(e, ns, key)
    require(obj and reg.scope(e, pid) == ns, "unknown plan")
    b = plan["binding"]
    t = lab_jobs.get(e, b["model"])
    m = reg.fetch(e, ns, "model", b["model"], 1)
    control = reg.fetch(e, ns, "dataset", b["dataset"], b["version"])
    base = rights(e, ns, control)
    train = reg.allowed(e, t)
    require(
        t["project"] == pid == control["project"]
        and t["status"] == "COMPLETED"
        and b["inputs"] == digest([t, m, train, base, control])
        and b["weights"] == m["digest"]
        and b["base"] == control["base"]
        and b["checkpoint"] == t["checkpoint"]
        and b["test_digest"] == control["digest"]
        and b["architecture"] == base["architecture"],
        "trial inputs changed",
    )
    if full:
        artifact(e, ns, t, m)
        data.copy_base(
            reg.path_for(e.root, ns, base["digest"], create=False),
            base["digest"],
            architecture=data.Architecture.model_validate(base["architecture"]),
        )
        reg.read(e.root, ns, train["digest"])
        rows = json.loads(reg.read(e.root, ns, control["digest"]))
        require(
            digest(controls.tags(ns, control, rows)) == plan["claims"], "bad claims"
        )
        controls.verify(e, ns, plan)
    if obj["status"] == "READY":
        require(
            b["limits"] == lab_jobs.bounds(e, pid)
            and b["environment"] == env.stamp()
            and b["algorithm"] == algorithm()
            and plan["criteria"] == GATE,
            "changed plan",
        )
    item = receipt(plan, obj)
    if "result" in obj:
        saved = report(e, ns, plan, obj)
        if full:
            check_rule(saved["measurements"]["repeat_exact"], rows)
        item["result"] = {
            k: saved[k] for k in ("outcome", "measurements", "sandbox_ns", "created")
        }
        item["result"]["digest"] = obj["result"]["digest"]
    alive(control, base, train)
    return item


def public(e, pid, ns):
    out = []
    for (key,) in e.db.execute(
        """SELECT id FROM lab_objects WHERE scope=? AND kind=?
        ORDER BY json_extract(body,'$.created') DESC LIMIT 20""",
        (ns, KIND),
    ):
        try:
            out.append(inspect_trial(e, pid, ns, key))
        except ERRORS:
            out.append({"id": key, "status": "BLOCKED"})
    return out


def main():
    from .engine import Engine
    from .policy import load as settings

    parser = argparse.ArgumentParser(
        description="Private offline Pilot C, no serving or training"
    )
    parser.add_argument("project")
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan")
    plan.add_argument("model")
    plan.add_argument("manifest", type=Path)
    plan.add_argument("control", type=Path)
    plan.add_argument("--attest-independent-rights", action="store_true", required=True)
    actions.add_parser("run").add_argument("--plan", required=True)
    actions.add_parser("verify").add_argument("id")
    args = parser.parse_args()
    try:
        e = Engine(settings(), existing=True)
        e.live_memory_config = True
        try:
            if args.action == "plan":
                meta = controls.Control.model_validate(
                    json.loads(
                        reg.regular(args.manifest, 8192), object_pairs_hook=reg.unique
                    )
                )
                item = register(
                    e, args.project, args.model, meta, reg.regular(args.control)
                )
            elif args.action == "run":
                item = asyncio.run(run(e, args.project, args.plan))
                item.pop("scope")
            else:
                with e.lock("lab-measurement", shared=True), e.transaction():
                    e.assert_current()
                    item = inspect_trial(
                        e, args.project, reg.scope(e, args.project), args.id, full=True
                    )
            print(json.dumps(item, allow_nan=False))
        finally:
            e.db.close()
    except Exception:  # noqa: BLE001 - never echo material
        parser.error(
            "Unavailable trial, changed inputs, missing grant or failed isolated evaluation"
        )


if __name__ == "__main__":
    main()

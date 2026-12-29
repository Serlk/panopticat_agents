"""Operator-only, paired retrieval evaluation. Never execute project plugin code."""

import asyncio
import json
import math
import time
import uuid
from typing import Annotated, Literal

from pydantic import Field

from . import (
    file_view,
    lab_factory,
    lab_jobs,
    lab_metrics,
    lab_plugins,
    lab_workloads,
    profiles,
    routing,
    runtime,
)
from . import lab_registry as reg
from .policy import Strict, require

MAX_INPUT = 2 * 1024**2
MAX_REPLY = 8192
Count = Annotated[int, Field(ge=0, le=400000)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Metric = Literal["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]


class Request(Strict):
    project: reg.ID
    evaluation: lab_metrics.Evaluation


class Delta(Strict):
    mean: float = Field(ge=-1, le=1, allow_inf_nan=False)
    win: Count
    loss: Count
    tie: Count


class Scores(Strict):
    scores: dict[Metric, Score] = Field(min_length=4, max_length=4)
    map_at_k: Score
    duplicate_positions: Count
    judged_positions: Count
    returned_positions: Count


class Pair(Strict):
    k: int = Field(ge=1, le=200)
    baseline: Scores
    candidate: Scores
    paired_delta: dict[Metric, Delta] = Field(min_length=4, max_length=4)


class Reply(Strict):
    api: int = Field(ge=1, le=1)
    request: str = Field(pattern=r"^[a-f0-9]{64}$")
    cases: int = Field(ge=1, le=2000)
    results: list[Pair] = Field(min_length=1, max_length=3)


def pack(data, cutoffs):
    rows = []
    for case in data.cases:
        mapping = {key: i for i, key in enumerate(case.relevance)}
        row = [list(case.relevance.values())]
        for side in (case.baseline, case.candidate):
            row.append(
                [
                    mapping.setdefault(key, len(mapping))
                    for key in side.ids[: cutoffs[-1]]
                ]
            )
        rows.append(row)
    return reg.encode(
        {"api": 1, "nonce": uuid.uuid4().hex, "cutoffs": cutoffs, "cases": rows}
    )


def validate(raw, request, data, cutoffs):
    require(len(raw) <= MAX_REPLY, "oversize reply")
    reply = Reply.model_validate(json.loads(raw, object_pairs_hook=reg.unique))
    require(
        reply.request == reg.sha(request)
        and reply.cases == len(data.cases)
        and [r.k for r in reply.results] == cutoffs,
        "response mismatch",
    )
    for result in reply.results:
        for name in ("baseline", "candidate"):
            side = getattr(result, name)
            duplicates = judged = returned = 0
            for case in data.cases:
                ids = getattr(case, name).ids[: result.k]
                duplicates += len(ids) - len(set(ids))
                judged += sum(key in case.relevance for key in ids)
                returned += len(ids)
            require(
                (duplicates, judged, returned)
                == (
                    side.duplicate_positions,
                    side.judged_positions,
                    side.returned_positions,
                ),
                "position mismatch",
            )
        for key, d in result.paired_delta.items():
            diff = result.candidate.scores[key] - result.baseline.scores[key]
            require(
                d.win + d.loss + d.tie == reply.cases
                and math.isclose(d.mean, diff, abs_tol=1e-12),
                "invalid comparison",
            )
    return reply.model_dump(exclude={"request"})


async def check_revision(e, pid, revision, reload_policy):
    # git_safe may run multiple bounded subprocesses. Never hold a SQLite
    # writer lock or block the event loop while waiting for them.
    ns = reg.scope(e, pid)
    _, git = file_view.project_git(e, pid)
    require(
        (await asyncio.to_thread(git.git, "rev-parse", "--verify", "HEAD^{commit}"))
        .decode("ascii")
        .strip()
        == revision,
        "revision changed",
    )
    if reload_policy:
        require(e.cfg == reload_policy(), "policy changed")
    return ns


def snapshot(e, pid, name, version, agent, category, shadow, ns):
    require(reg.scope(e, pid) == ns, "project changed")
    row = reg.fetch(e, ns, "extension", name, version)
    require(
        (
            row["project"],
            row["id"],
            row["version"],
            row["agent"],
            row["category"],
            row["kind"],
            row["status"],
        )
        == (
            pid,
            name,
            version,
            agent,
            category,
            "evaluation",
            "SHADOW" if shadow else "ACTIVE",
        ),
        "inactive or outside scope",
    )
    options = e.options()
    require(
        not options["paused"]
        and profiles.stored(e, pid)[1].lifecycle_stage not in ("PAUSED", "ARCHIVED"),
        "paused",
    )
    spec = lab_factory.verify(e, ns, row)
    driver = reg.regular(lab_plugins.DRIVER, 65536)
    require(row["contract"] == lab_plugins.contract(spec, driver), "driver changed")
    generation = e.db.execute(
        """SELECT max(seq) FROM lab_history
        WHERE scope=? AND kind='extension' AND id=? AND version=?""",
        (ns, name, version),
    ).fetchone()[0]
    require(generation is not None, "missing lifecycle")
    bounds = lab_jobs.bounds(e, pid)
    mode = "SAFE" if bounds["safe"] else options["mode"] or e.cfg.default_mode
    stamp = (ns, generation, row["task"], row["digest"], row["contract"], bounds, mode)
    return stamp, row, spec, driver


async def execute(cfg, driver, request):
    require(len(request) <= min(cfg.bound, MAX_INPUT), "input limit")
    limits = cfg.resource_limits
    limits.cpu_percent = min(limits.cpu_percent, 100)
    limits.memory_mb = min(limits.memory_mb, 256)
    limits.processes = min(limits.processes, 8)
    limits.disk_mb = min(limits.disk_mb, 8)
    cfg.max_output_size = min(cfg.max_output_size, MAX_REPLY)
    cfg._tools = ["python3"]
    # Fixed host source, pinned by the contract. No reopening a mutable path
    # after validation. The command line never contains operator input.
    argv = runtime.base(cfg, python_only=True) + [
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "-S",
        "-B",
        "-c",
        driver.decode("utf8"),
    ]
    try:
        code, out, err = await runtime.run(
            cfg, argv, request, cfg.max_output_size, min(10, cfg.task_timeout)
        )
    except runtime.Failure:
        raise ValueError("isolated evaluation failed") from None
    require(
        code == 0 and not err and len(out) <= cfg.max_output_size, "evaluation failed"
    )
    return out


async def run(
    e, pid, name, version, agent, category, raw, *, shadow=False, reload_policy=None
):
    require(
        type(version) is int
        and type(shadow) is bool
        and type(raw) is bytes
        and len(raw) <= MAX_INPUT,
        "invalid evaluation input",
    )
    request = Request.model_validate(json.loads(raw, object_pairs_hook=reg.unique))
    require(request.project == pid, "wrong project")
    data = request.evaluation
    args = (e, pid, name, version, agent, category, shadow)
    ns = await check_revision(e, pid, data.revision, reload_policy)
    # Do not wait between Git validation and the admission snapshot.
    with lab_workloads.immediate(e):
        stamp, _, spec, driver = snapshot(*args, ns)
    ns, _, _, _, _, bounds, mode = stamp
    job = {"project": pid, "task_id": uuid.uuid4().hex, "profile": bounds}
    cfg = routing.execution(e, job)
    require(len(raw) <= cfg.bound, "input limit")
    encoded = pack(data, spec.cutoffs)
    with e.slot(mode, job, workload="EVALUATION"):
        start = time.perf_counter_ns()
        out = await execute(cfg, driver, encoded)
        elapsed = time.perf_counter_ns() - start
    # Slot cleanup must succeed before a trial becomes eligible for activation.
    result = validate(out, encoded, data, spec.cutoffs)
    await lab_workloads.confirm_cpu(e, job["task_id"])
    checked = await check_revision(e, pid, data.revision, reload_policy)
    with lab_workloads.immediate(e):
        current, row, _, _ = snapshot(*args, checked)
        require(current == stamp, "evaluation scope changed")
        row["calls"] += 1
        row["elapsed_ns"] += elapsed
        row["shadow_calls"] = row.get("shadow_calls", 0) + int(shadow)
        row["cases_scored"] = row.get("cases_scored", 0) + result["cases"]
        lab_factory.save(e, ns, row, False)
        e.emit(
            "LAB_EXTENSION_EVALUATED",
            source="lab",
            project=pid,
            payload={
                "status": row["status"],
                "version": version,
                "cases": result["cases"],
            },
        )
    return {
        "result": result,
        "revision": data.revision,
        "version": version,
        "digest": row["digest"],
        "contract": row["contract"],
        "evaluation_digest": reg.sha(reg.encode(data.model_dump())),
        "shadow": shadow,
        "elapsed_ns": elapsed,
    }

"""One predeclared test per ordered pair of weights and holdout in this registry."""

import math
import time
from decimal import Decimal
from typing import Literal

from pydantic import Field, model_validator

from . import lab_registry as reg
from .policy import Strict, require

KIND = "paired_plan"
LIMIT = 8192


class Criteria(Strict):
    hypothesis: Literal["quality", "latency"]
    min_gain: float = Field(ge=0, le=1, allow_inf_nan=False)
    min_saved_ms: float = Field(ge=0, le=10000, allow_inf_nan=False)
    max_p95_ms: float = Field(gt=0, le=10000, allow_inf_nan=False)

    @model_validator(mode="after")
    def meaningful(self):
        require(
            (self.min_gain > 0 and self.min_saved_ms == 0)
            if self.hypothesis == "quality"
            else (self.min_saved_ms > 0 and self.min_gain == 0),
            "choose one measurable improvement",
        )
        return self


class Plan(Strict):
    protocol: Literal["paired-cpu-v1"]
    policy: Literal["holdout-v1"]
    methodology: reg.Digest
    id: reg.Digest
    scope: reg.Digest
    binding: reg.Digest
    algorithm: reg.Digest
    criteria: Criteria
    created: float = Field(gt=0, allow_inf_nan=False)
    baseline: reg.Digest
    candidate: reg.Digest
    test_digest: reg.Digest
    benchmark: reg.Benchmark
    method: reg.Method
    baseline_run: reg.ID
    candidate_run: reg.ID
    dataset: reg.ID
    dataset_version: reg.Version


class Decision(Strict):
    plan: reg.Digest
    digest: reg.Digest
    criteria: Criteria
    declared_at: float = Field(gt=0, allow_inf_nan=False)
    verdict: Literal["MET", "NOT_MET"]
    rule_pass: bool
    preserved: bool
    primary_pass: bool
    latency_pass: bool
    regressions: list[
        Literal[
            "accuracy",
            "loss",
            "fp",
            "fn",
            "brier",
            "ece",
            "mrr",
            "recall_at_5",
            "f1",
            "ndcg_at_5",
        ]
    ] = Field(max_length=9)


def decide(plan, quality, timings, deltas):
    """Use the original, unrounded metrics before the compact projection."""
    c = plan.criteria
    a, b = quality["incumbent"], quality["candidate"]
    metric = quality["metric"]
    require(quality["status"] in ("PASSED", "NOT_IMPROVED"), "insufficient support")
    higher = [metric]
    lower = []
    if metric == "f1":
        higher.append("accuracy")
        lower.extend(["loss", "fp", "fn", "brier"])
        if plan.benchmark.target in reg.DIAGNOSTICS:
            lower.append("ece")
    else:
        higher.extend(["mrr", "recall_at_5"])
    require(
        all(math.isfinite(result[k]) for k in higher + lower for result in (a, b)),
        "invalid metric",
    )
    regressions = [k for k in higher if b[k] < a[k]] + [k for k in lower if b[k] > a[k]]
    # The standard evaluator checks the rule before the incumbent. A tie
    # against the incumbent is permitted only for the latency hypothesis.
    rule = quality["reason"] in ("passed", "incumbent_not_beaten")
    primary = (
        Decimal(str(b[metric])) - Decimal(str(a[metric])) >= Decimal(str(c.min_gain))
        if c.hypothesis == "quality"
        else all(
            deltas[k] <= -c.min_saved_ms
            for k in ("median_delta_ms", "ab_delta_ms", "ba_delta_ms")
        )
    )
    latency = timings[1]["p95_ms"] <= c.max_p95_ms
    return Decision(
        plan=plan.id,
        digest=digest(plan),
        criteria=c,
        declared_at=plan.created,
        verdict="MET"
        if rule and not regressions and primary and latency
        else "NOT_MET",
        rule_pass=rule,
        preserved=not regressions,
        primary_pass=primary,
        latency_pass=latency,
        regressions=regressions,
    )


def digest(plan):
    return reg.sha(reg.encode(plan.model_dump()))


def details(plan, status, result=None):
    row = {"id": plan.id, "version": 1, "digest": digest(plan), "status": status}
    if result is not None:
        row.update(result=result)
    return row


def load(e, ns, key):
    row = e.db.execute(
        "SELECT digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=1",
        (ns, KIND, key),
    ).fetchone()
    if not row:
        return None, None
    sha, body = row
    raw = reg.regular(reg.path_for(e.root, ns, sha, create=False), LIMIT)
    plan = Plan.model_validate_json(raw)
    require(
        reg.sha(raw) == sha == digest(plan) and plan.scope == ns and plan.id == key,
        "plan corrupted",
    )
    obj = reg.fetch(e, ns, KIND, key, 1)
    require(
        obj["status"] in ("READY", "STARTED", "RECORDED", "INTERRUPTED")
        and body == reg.encode(details(plan, obj["status"], obj.get("result"))).decode()
        and ("result" in obj) == (obj["status"] == "RECORDED"),
        "invalid or historical plan",
    )
    return plan, obj


def prepare(e, pid, ns, req, arms, test, binding, algorithm, criteria, methodology):
    a, b = (m["digest"] for m, _ in arms)
    # Dataset aliases, run IDs and thresholds cannot create additional trials.
    key = reg.sha(reg.encode([ns, a, b, test["digest"]]))
    old, obj = load(e, ns, key)
    plan = Plan(
        protocol="paired-cpu-v1",
        policy="holdout-v1",
        methodology=methodology,
        id=key,
        scope=ns,
        binding=binding,
        algorithm=algorithm,
        criteria=criteria,
        created=old.created if old else time.time(),
        baseline=a,
        candidate=b,
        test_digest=test["digest"],
        benchmark=reg.Benchmark.model_validate(test["benchmark"]),
        method=test["method"],
        baseline_run=req.baseline,
        candidate_run=req.candidate,
        dataset=req.dataset,
        dataset_version=req.version,
    )
    if old:
        require(plan == old and digest(plan) == digest(old), "plan conflict")
    else:
        data = reg.encode(plan.model_dump())
        require(len(data) <= LIMIT, "oversize")
        reg.put(e.root, ns, data)
        obj = details(plan, "READY")
        reg.register(e, pid, ns, KIND, obj)
    return plan, obj


def transition(e, pid, plan, status, result=None):
    old, obj = load(e, plan.scope, plan.id)
    require(
        old == plan
        and (obj["status"], status)
        in {("READY", "STARTED"), ("STARTED", "RECORDED"), ("STARTED", "INTERRUPTED")}
        and (result is not None) == (status == "RECORDED"),
        "plan consumed",
    )
    new = details(plan, status, result)
    require(
        e.db.execute(
            "UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=1 AND body=?",
            (
                reg.encode(new).decode(),
                plan.scope,
                KIND,
                plan.id,
                reg.encode(obj).decode(),
            ),
        ).rowcount
        == 1,
        "plan changed",
    )
    reg.event(e, pid, plan.scope, KIND, new)


def verify(e, report, sha):
    d = report.decision
    plan, obj = load(e, report.scope, d.plan)
    require(
        plan
        and obj == details(plan, "RECORDED", {"id": report.id, "digest": sha})
        and d.digest == digest(plan)
        and plan.binding == report.binding
        and d.criteria == plan.criteria
        and d.declared_at == plan.created <= report.measured_at
        and plan.algorithm == report.algorithm
        and plan.benchmark == report.benchmark
        and (report.a.weights, report.b.weights, report.test_digest)
        == (plan.baseline, plan.candidate, plan.test_digest)
        and (
            report.request.baseline,
            report.request.candidate,
            report.request.dataset,
            report.request.version,
        )
        == (plan.baseline_run, plan.candidate_run, plan.dataset, plan.dataset_version),
        "unbound decision",
    )

"""Owner-only, paired CPU scoring. No serving, promotion or user-supplied scores."""

import argparse
import secrets
import sqlite3
import time
from statistics import median
from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import lab_capacity, lab_cpu, lab_diagnostics, lab_pilots, lab_workloads
from . import lab_hypothesis as hypothesis
from . import lab_registry as reg
from . import lab_release as release
from .lab_measurements import hardware
from .policy import Strict, load, require
from .store import Store

KIND = "paired_benchmark"
LIMIT = 8192
ModelId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Millis = Annotated[float, Field(ge=0, le=10000, allow_inf_nan=False)]
Delta = Annotated[float, Field(ge=-10000, le=10000, allow_inf_nan=False)]
ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    RuntimeError,
    OverflowError,
    RecursionError,
    IndexError,
)


class Request(Strict):
    baseline: ModelId
    candidate: ModelId
    dataset: reg.ID
    version: reg.Version


class Arm(Strict):
    weights: reg.Digest
    training: reg.Digest
    score: Score
    p50_ms: Millis
    p95_ms: Millis
    cpu_mean_ms: Millis


class Scores(Strict):
    a: Annotated[float, Field(ge=0, le=100000, allow_inf_nan=False)]
    b: Annotated[float, Field(ge=0, le=100000, allow_inf_nan=False)]


def secondary(metric, target):
    if metric == "ndcg_at_5":
        return ("mrr", "recall_at_5", "precision_at_5")
    return (
        "accuracy",
        "precision",
        "recall",
        "loss",
        "brier",
        "tp",
        "tn",
        "fp",
        "fn",
    ) + (("ece",) if target in reg.DIAGNOSTICS else ())


class Report(Strict):
    protocol: Literal["paired-cpu-v1"]
    id: ModelId
    scope: reg.Digest
    binding: reg.Digest
    request: Request
    benchmark: reg.Benchmark
    method: reg.Method
    test_digest: reg.Digest
    environment: reg.Digest
    algorithm: reg.Digest
    measured_at: float = Field(gt=0, allow_inf_nan=False)
    node: Literal["local-cpu"]
    arch: Literal["x86_64", "aarch64", "other"]
    available_cpus: int | None = Field(ge=1, le=1000000)
    process_peak_rss_bytes: int | None = Field(gt=0, le=2**53 - 1)
    rows: int = Field(ge=1, le=100000)
    groups: int = Field(ge=1)
    pairs: Literal[20]
    metric: Literal["f1", "ndcg_at_5"]
    rule: Score
    a: Arm
    b: Arm
    median_delta_ms: Delta
    ab_delta_ms: Delta
    ba_delta_ms: Delta
    decision: hypothesis.Decision | None = None
    secondary_scores: dict[str, Scores] | None = Field(default=None, max_length=10)

    @model_validator(mode="after")
    def consistent(self):
        require(
            self.groups <= self.rows
            and self.a.p50_ms <= self.a.p95_ms
            and self.b.p50_ms <= self.b.p95_ms
            and self.request.baseline != self.request.candidate
            and (self.method == "linear") == (self.metric == "f1"),
            "invalid pair",
        )
        extra = self.secondary_scores
        if extra is not None:
            require(
                set(extra) == set(secondary(self.metric, self.benchmark.target)),
                "wrong metric set",
            )
            for arm in ("a", "b"):
                counts = []
                for key, pair in extra.items():
                    value = getattr(pair, arm)
                    if key in ("tp", "fp", "tn", "fn"):
                        require(value.is_integer(), "invalid count")
                        counts.append(value)
                    elif key != "loss":
                        require(value <= 1, "invalid ratio")
                if counts:
                    require(sum(counts) == self.rows, "incomplete confusion matrix")
        return self


def capture(e, pid, ns, req):
    require(reg.scope(e, pid) == ns and req.baseline != req.candidate, "invalid pair")
    test = reg.permissions(reg.fetch(e, ns, "dataset", req.dataset, req.version))
    require(
        test["evaluate"]
        and test["purposes"] == ["evaluate"]
        and test["project"] == pid
        and test["id"] == req.dataset
        and test["version"] == req.version
        and test["splits"]["test"] == test["rows"]
        and test.get("benchmark")
        and not release.extraction(test),
        "independent numeric test required",
    )
    arms = []
    for key in (req.baseline, req.candidate):
        model = reg.fetch(e, ns, "model", key, 1)
        require(
            model["id"] == key
            and model["version"] == 1
            and model["status"]
            in {"CANDIDATE", "VALIDATED", "SHADOW", "APPROVED", "ACTIVE", "RETIRED"}
            and model["architecture"] == test["method"],
            "ineligible arm",
        )
        scope, train = release.eligible_metadata(e, pid, model, serving=False)
        require(
            scope == ns
            and train["project"] == pid
            and train["id"] == model["dataset"]
            and train["version"] == model["dataset_version"]
            and train.get("benchmark") == test["benchmark"],
            "different contract",
        )
        arms.append((model, train))
    return arms, test


def binding(arms, test):
    # Model lifecycle changes alone do not change historical scoring. A new
    # assessment epoch, training source, grant or build invalidates the pair.
    keys = (
        "id",
        "version",
        "environment",
        "source",
        "architecture",
        "format",
        "parameters",
        "digest",
        "assessment_epoch",
    )
    return reg.sha(reg.encode([test, [([m.get(k) for k in keys], t) for m, t in arms]]))


def expiry(arms, test):
    return min(test["expires"], *(t["expires"] for _, t in arms))


def timed(features, weights):
    deadline = time.monotonic() + 10

    def score(i):
        return tuple(lab_cpu.prob(weights[i], x) for x in features)

    warm = [score(0), score(1)]
    elapsed, cpu = [[], []], [0, 0]
    for pair in range(20):
        for i in (0, 1) if pair % 2 == 0 else (1, 0):
            start_cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            actual = score(i)
            end = time.perf_counter_ns()
            cpu[i] += time.process_time_ns() - start_cpu
            require(
                actual == warm[i] and time.monotonic() <= deadline,
                "unstable scoring or time limit",
            )
            elapsed[i].append(end - start)
            del actual
    deltas = [b - a for a, b in zip(*elapsed, strict=True)]
    return [
        {
            "p50_ms": median(t) / 1e6,
            "p95_ms": sorted(t)[18] / 1e6,
            "cpu_mean_ms": c / 20e6,
        }
        for t, c in zip(elapsed, cpu, strict=True)
    ], {
        "median_delta_ms": median(deltas) / 1e6,
        "ab_delta_ms": median(deltas[::2]) / 1e6,
        "ba_delta_ms": median(deltas[1::2]) / 1e6,
    }


def algorithm(contract):
    return (
        lab_diagnostics.stamp()
        if contract.target in reg.DIAGNOSTICS
        else lab_pilots.stamp()
    )


def methodology():
    return reg.sha(reg.encode(lab_pilots.scoring_sources((timed, hypothesis.decide))))


def measure(e, ns, req, arms, test, plan=None):
    node = hardware()
    contract = reg.Benchmark.model_validate(test["benchmark"])
    stamp = algorithm(contract)
    require(not plan or stamp == plan.algorithm, "algorithm changed")
    weights = [release.weights(e, ns, m) for m, _ in arms]
    rows = lab_pilots.holdout(e, ns, *arms[0], test, weights[0])
    require(
        rows == lab_pilots.holdout(e, ns, *arms[1], test, weights[1]), "changed holdout"
    )
    if contract.target in reg.DIAGNOSTICS:
        quality = lab_diagnostics.compare(rows, contract, weights[1], weights[0])
    else:
        quality = lab_pilots.compare(
            rows, test["method"], contract.target, weights[1], weights[0]
        )
    require(quality["status"] != "INCONCLUSIVE", "insufficient support")
    metric = quality["metric"]
    timings, deltas = timed([r[2] for r in rows], weights)
    require(node == hardware(), "changed hardware")

    def arm(i, name):
        m, train = arms[i]
        return Arm(
            weights=m["digest"],
            training=train["digest"],
            score=quality[name][metric],
            **timings[i],
        )

    return Report(
        protocol="paired-cpu-v1",
        id=f"{time.time_ns():016x}" + secrets.token_hex(8),
        scope=ns,
        binding=binding(arms, test),
        request=req,
        benchmark=contract,
        method=test["method"],
        test_digest=test["digest"],
        algorithm=stamp,
        environment=arms[0][0]["environment"],
        measured_at=time.time(),
        process_peak_rss_bytes=release.process_peak_rss(),
        rows=len(rows),
        groups=quality["groups"],
        pairs=20,
        metric=metric,
        rule=quality["baseline"][metric],
        a=arm(0, "incumbent"),
        b=arm(1, "candidate"),
        secondary_scores={
            k: Scores(a=quality["incumbent"][k], b=quality["candidate"][k])
            for k in secondary(metric, contract.target)
        },
        decision=hypothesis.decide(plan, quality, timings, deltas) if plan else None,
        **node,
        **deltas,
    )


def metadata(key, digest):
    return {"id": key, "version": 1, "digest": digest, "status": "RECORDED"}


def fields(report, *, public=False):
    exclude = {"scope", "binding"} if public else set()
    if report.decision is None:
        exclude.add("decision")
    if report.secondary_scores is None:
        exclude.add(
            "secondary_scores"
        )  # Keep original signed bytes for legacy reports.
    return report.model_dump(exclude=exclude)


def read_report(e, ns, key, digest, body):
    require(body == reg.encode(metadata(key, digest)).decode(), "historical")
    raw = reg.regular(reg.path_for(e.root, ns, digest, create=False), LIMIT)
    require(reg.sha(raw) == digest, "damaged")
    report = Report.model_validate_json(raw)
    require(
        reg.encode(fields(report)) == raw and report.id == key and report.scope == ns,
        "unbound",
    )
    if report.decision:
        hypothesis.verify(e, report, digest)
    return report


def replay(writer, ns, plan, obj):
    receipt = obj["result"]
    key, sha = receipt["id"], receipt["digest"]
    row = writer.db.execute(
        "SELECT body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=1 AND digest=?",
        (ns, KIND, key, sha),
    ).fetchone()
    require(row, "missing result")
    report = read_report(writer, ns, key, sha, row[0])
    require(
        report.decision and report.decision.digest == hypothesis.digest(plan),
        "wrong plan",
    )
    return fields(report, public=True) | {"digest": sha}


def record(reader, pid, req, criteria=None, *, plan_only=False):
    require(not plan_only or criteria is not None, "criteria required")
    reader.assert_current()
    with release.snapshot(reader):
        ns = reg.scope(reader, pid)
        arms, test = capture(reader, pid, ns, req)
    writer = Store(reader.cfg, existing=True)
    try:
        with writer.lock("lab-measurement", shared=True):
            reader.assert_current()
            writer.assert_current()
            plan = None
            if criteria:
                stamp = algorithm(reg.Benchmark.model_validate(test["benchmark"]))
                protocol = methodology()
                with writer.transaction():
                    require(
                        (arms, test) == capture(writer, pid, ns, req),
                        "changed experiment",
                    )
                    plan, obj = hypothesis.prepare(
                        writer,
                        pid,
                        ns,
                        req,
                        arms,
                        test,
                        binding(arms, test),
                        stamp,
                        criteria,
                        protocol,
                    )
                    if plan_only:
                        response = obj | {
                            "criteria": criteria.model_dump(),
                            "declared_at": plan.created,
                        }
                    elif obj["status"] == "RECORDED":
                        response = replay(writer, ns, plan, obj)
                    else:
                        response = None
                    writer.assert_current()
                    require(time.time() < expiry(arms, test), "expired grant")
                writer.assert_current()
                if response is not None:
                    return response
            with writer.lock("capacity"), writer.lock("slot-0"):
                if plan:
                    # Re-read after acquiring both locks. A racing owner may
                    # have committed or disappeared since preparation.
                    with writer.transaction():
                        reader.assert_current()
                        writer.assert_current()
                        latest, obj = hypothesis.load(writer, ns, plan.id)
                        require(
                            plan == latest
                            and (arms, test) == capture(writer, pid, ns, req),
                            "changed experiment",
                        )
                        if obj["status"] == "STARTED":
                            hypothesis.transition(writer, pid, plan, "INTERRUPTED")
                        response = (
                            replay(writer, ns, plan, obj)
                            if obj["status"] == "RECORDED"
                            else None
                        )
                        require(time.time() < expiry(arms, test), "expired grant")
                    writer.assert_current()
                    if response is not None:
                        return response
                    require(obj["status"] == "READY", "plan consumed")
                    require(methodology() == plan.methodology, "methodology changed")
                require(not lab_capacity.blocked(writer), "reserved")
                with lab_workloads.worker(
                    writer,
                    "slot-0",
                    secrets.token_hex(16),
                    "INFERENCE",
                    external_project=pid,
                ):
                    with writer.transaction():
                        reader.assert_current()
                        writer.assert_current()
                        require(
                            (arms, test) == capture(writer, pid, ns, req),
                            "changed experiment",
                        )
                        from . import classifier_trial

                        if classifier_trial.exposure_source(test):
                            import json

                            classifier_trial.expose(
                                writer,
                                ns,
                                test,
                                json.loads(reg.read(writer.root, ns, test["digest"])),
                            )
                        if plan:
                            hypothesis.transition(writer, pid, plan, "STARTED")
                    try:
                        result = run_once(
                            reader, writer, pid, ns, req, arms, test, plan
                        )
                    except (*ERRORS, sqlite3.Error):
                        if plan and not writer.db.in_transaction:
                            with writer.transaction():
                                hypothesis.transition(writer, pid, plan, "INTERRUPTED")
                        raise
            writer.assert_current()
            return result
    finally:
        writer.db.close()


def run_once(reader, writer, pid, ns, req, arms, test, plan):
    report = measure(reader, ns, req, arms, test, plan)
    require(not plan or methodology() == plan.methodology, "methodology changed")
    data = reg.encode(fields(report))
    require(len(data) <= LIMIT, "oversize")
    require(algorithm(report.benchmark) == report.algorithm, "algorithm changed")
    with writer.transaction():
        reader.assert_current()
        writer.assert_current()
        require((arms, test) == capture(writer, pid, ns, req), "changed experiment")
        for m, train in arms:
            release.weights(writer, ns, m)
            reg.read(writer.root, ns, train["digest"])
        reg.read(writer.root, ns, test["digest"])
        digest = reg.put(writer.root, ns, data)
        reg.register(writer, pid, ns, KIND, metadata(report.id, digest))
        if plan:
            hypothesis.transition(
                writer, pid, plan, "RECORDED", {"id": report.id, "digest": digest}
            )
            hypothesis.verify(writer, report, digest)
        writer.assert_current()
        require(time.time() < expiry(arms, test), "expired grant")
    return fields(report, public=True) | {"digest": digest}


def public(e, pid, ns):
    """Bounded projection for the private Lab. Never run either model on refresh."""
    cards = []
    # Repeat runs share eligibility checks only inside this one SQLite snapshot.
    verified = {}
    try:
        version = e.db.execute("PRAGMA data_version").fetchone()[0]
        with release.snapshot(e):
            for key, digest, body in e.db.execute(
                "SELECT id,digest,body FROM lab_objects WHERE scope=? AND kind=? AND version=1 ORDER BY id DESC LIMIT 12",
                (ns, KIND),
            ):
                try:
                    r = read_report(e, ns, key, digest, body)
                    request_key = reg.encode(r.request.model_dump())
                    if request_key not in verified:
                        arms, test = capture(e, pid, ns, r.request)
                        verified[request_key] = (
                            binding(arms, test),
                            expiry(arms, test),
                        )
                    expected, expires = verified[request_key]
                    require(r.binding == expected, "stale")
                    cards.append(
                        (
                            expires,
                            fields(r, public=True) | {"digest": digest},
                        )
                    )
                except ERRORS:
                    continue
        e.assert_current()
        require(not cards or ns == reg.scope(e, pid), "changed project")
        if e.db.execute("PRAGMA data_version").fetchone()[0] == version:
            return [card for expires, card in cards if time.time() < expires]
    except ERRORS:
        pass
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "baseline", "candidate", "dataset"):
        parser.add_argument(name)
    parser.add_argument("version", type=int)
    parser.add_argument("--hypothesis", choices=["quality", "latency"])
    parser.add_argument("--min-gain", type=float)
    parser.add_argument("--min-saved-ms", type=float)
    parser.add_argument("--max-p95-ms", type=float)
    parser.add_argument("--plan-only", action="store_true")
    args = vars(parser.parse_args())
    try:
        pid = args.pop("project")
        plan_only = args.pop("plan_only")
        criteria = {
            key: args.pop(key)
            for key in ("hypothesis", "min_gain", "min_saved_ms", "max_p95_ms")
        }
        if any(v is not None for v in criteria.values()):
            for key in ("min_gain", "min_saved_ms"):
                if criteria[key] is None:
                    criteria[key] = 0.0
            criteria = hypothesis.Criteria.model_validate(criteria)
        else:
            criteria = None
        req = Request.model_validate(args)
        reader = Store(load(), read_only=True)
        try:
            print(
                reg.encode(
                    record(reader, pid, req, criteria, plan_only=plan_only)
                ).decode()
            )
        finally:
            reader.db.close()
    except (*ERRORS, sqlite3.Error):
        parser.error("paired benchmark requirements not met")


if __name__ == "__main__":
    main()

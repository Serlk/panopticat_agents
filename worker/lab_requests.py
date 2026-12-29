"""One private CPU request. The caller supplies features, never document text or labels."""

import itertools
import json
import math
import secrets
import time
from statistics import median
from typing import Annotated, Literal

from pydantic import Field

from . import lab_capacity, lab_fusion, lab_pilots, lab_workloads
from . import lab_registry as reg
from . import lab_release as release
from .policy import Strict, require
from .store import Store

Number = Annotated[float, Field(ge=-100, le=100, allow_inf_nan=False)]
Extra = Annotated[list[Number], Field(max_length=128)]


class Classification(Strict):
    benchmark: reg.Benchmark
    kind: Literal["task", "plan", "analyze", "research"]
    extra: Extra


class Candidate(Strict):
    lexical: Number | None
    cosine: Number | None
    suggestion: bool
    extra: Extra


class Shortlist(Strict):
    benchmark: reg.Benchmark
    question: bool
    semantic: bool
    candidates: list[Candidate] = Field(min_length=1, max_length=release.MAX_ROWS)


class Item:
    """One independent case. Fusion and tie breaks only see this item's positions."""

    def __init__(self, method, value):
        self.method = method
        if method == "linear":
            task = Classification.model_validate(value)
            self.contract = task.benchmark
            self.rows = [[int(task.kind == k) for k in lab_pilots.KINDS] + task.extra]
            self.kind = task.kind
        elif method == "rerank":
            query = Shortlist.model_validate(value)
            self.contract = query.benchmark
            self.rows = [
                [
                    int(query.question),
                    int(query.semantic),
                    int(c.lexical is not None),
                    c.lexical or 0,
                    int(c.cosine is not None),
                    c.cosine or 0,
                    int(c.suggestion),
                    *c.extra,
                ]
                for c in query.candidates
            ]
            lab_pilots.validate(
                self.contract, method, [("test", "one", x, 0) for x in self.rows]
            )
        else:
            require(
                method in reg.DIAGNOSTICS
                and type(value) is list
                and value
                and type(value[0]) is dict,
                "unknown request",
            )
            self.contract = reg.Benchmark.model_validate(value[0]["benchmark"])
            self.rows = value

    def response(self, scores):
        from . import routing

        result = {
            "model": scores[0]["model"],
            "digest": scores[0]["digest"],
            "target": self.contract.target,
            "advisory": True,
        }
        if self.method == "rerank":
            baseline = lab_fusion.fusion_rank(
                [{"suggestion": True} if x[6] else {} for x in self.rows],
                {i: x[3] for i, x in enumerate(self.rows) if x[2]},
                {i: x[5] for i, x in enumerate(self.rows) if x[4]},
                bool(self.rows[0][0]),
                "NPU" if self.rows[0][1] else "TEXT",
            )
            require(len(baseline) == len(scores), "incomplete shortlist")
            result.update(
                baseline=baseline,
                order=sorted(baseline, key=lambda i: -scores[i]["score"]),
                scores=[s["score"] for s in scores],
            )
        elif self.method == "linear":
            score = scores[0]["score"]
            result.update(
                baseline=routing.default_category(self.kind) == self.contract.target,
                score=score,
                positive=score >= 0.5,
            )
        else:
            result["observations"] = scores
        return result


class Request:
    def __init__(self, method, raw):
        require(
            type(raw) is bytes and len(raw) <= release.MAX_BATCH, "oversized request"
        )
        value = json.loads(raw, object_pairs_hook=reg.unique)
        self.series = method in ("linear", "rerank") and type(value) is list
        values = value if self.series else [value]
        require(1 <= len(values) <= release.MAX_ROWS, "invalid series")
        self.items = [Item(method, obj) for obj in values]
        self.contract = self.items[0].contract
        require(
            all(item.contract == self.contract for item in self.items),
            "mixed feature contracts",
        )
        self.rows = [x for item in self.items for x in item.rows]
        require(len(self.rows) <= release.MAX_ROWS, "too many rows")

    def encode(self, scores):
        require(len(scores) == len(self.rows), "incomplete prediction")
        results = []
        start = 0
        for item in self.items:
            end = start + len(item.rows)
            results.append(item.response(scores[start:end]))
            start = end
        return reg.encode(results if self.series else results[0])


def handle(reader, pid, method, raw, original=None):
    start = time.perf_counter_ns()
    request = Request(method, raw)
    request.prepared = time.perf_counter_ns()
    encoded = release._checked_batch(
        reader, pid, method, request.rows, request=request, expected=original
    )
    end = time.perf_counter_ns()
    stages = (
        start,
        request.prepared,
        request.verified,
        request.scored,
        request.encoded,
        end,
    )
    return encoded, [b - a for a, b in itertools.pairwise(stages)]


def measure(reader, pid, method, raw, original):
    started = time.monotonic()
    expected, _ = handle(reader, pid, method, raw, original)
    samples = []
    cpu = 0
    for _ in range(20):
        require(time.monotonic() - started < 5, "benchmark budget exhausted")
        before = time.process_time_ns()
        actual, parts = handle(reader, pid, method, raw, original)
        cpu += time.process_time_ns() - before
        require(actual == expected, "non-repeatable response")
        samples.append(parts)
    require(time.monotonic() - started < 5, "benchmark budget exhausted")
    request = Request(method, raw)
    result = json.loads(expected)
    binding = result[0] if request.series else result
    totals = sorted(sum(parts) for parts in samples)
    names = ("prepare", "verify", "score", "output", "recheck")
    return {
        "protocol": "cpu-request-v1",
        "model": binding["model"],
        "digest": binding["digest"],
        "target": method,
        "rows": len(request.rows),
        "groups": len(request.items),
        "evaluations": sum(len(r["issues"]) for r in request.rows)
        if method == "diag_known_issue"
        else len(request.rows),
        "repetitions": len(samples),
        "repeatable": True,
        "batch_p50_ms": median(totals) / 1e6,
        "batch_p95_ms": totals[math.ceil(0.95 * len(samples)) - 1] / 1e6,
        "batch_cpu_mean_ms": cpu / len(samples) / 1e6,
        "process_peak_rss_bytes": release.process_peak_rss(),
        "mean_ms": sum(totals) / len(samples) / 1e6,
        "stages_ms": dict(
            zip(
                names,
                (sum(col) / len(samples) / 1e6 for col in zip(*samples, strict=True)),
                strict=True,
            )
        ),
    }


def run(reader, pid, method, raw, *, record, expected=None):
    """One scheduler lease. Measuring excludes waiting, CLI setup and persistence."""
    from . import lab_measurements

    reader.assert_current()
    with release.snapshot(reader):
        original = release.evidence(reader, pid, method)
        require(expected is None or original == expected, "admitted model changed")
    writer = Store(reader.cfg, existing=True)
    try:
        with (
            writer.lock("lab-measurement", shared=True),
            writer.lock("capacity"),
            writer.lock("slot-0"),
        ):
            reader.assert_current()
            writer.assert_current()
            require(not lab_capacity.blocked(writer), "reserved")
            with lab_workloads.worker(
                writer,
                "slot-0",
                secrets.token_hex(16),
                "INFERENCE",
                external_project=pid,
            ):
                if not record:
                    result, _ = handle(reader, pid, method, raw, original)
                else:
                    node = lab_measurements.hardware()
                    values = measure(reader, pid, method, raw, original)
                    result = reg.encode(
                        lab_measurements.persist(
                            reader, writer, pid, method, original, node, values
                        )
                    )
            reader.assert_current()
            writer.assert_current()
            # Releasing the lease can block behind a revocation transaction.
            # Only publish the response if its exact admission is still valid.
            release.recheck(reader, pid, method, original)
            return result
    finally:
        writer.db.close()

"""Owner-recorded CPU inference measurements, separate from signed evaluations."""

import math
import os
import platform
import time
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, model_validator

from . import lab_registry as reg
from .policy import Strict, require

KIND = "inference_measurement"
MAX_BYTES = 4096


class Sample(Strict):
    node: Literal["local-cpu"]
    arch: Literal["x86_64", "aarch64", "other"]
    available_cpus: int | None = Field(ge=1, le=1_000_000)
    scope: reg.Digest
    comparison: reg.Digest
    report_digest: reg.Digest
    model: str = Field(pattern=r"^[a-f0-9]{32}$")
    model_version: reg.Version
    digest: reg.Digest
    environment: reg.Digest
    target: reg.Method | reg.Diagnostic
    version: reg.Version
    measured_at: float = Field(gt=0, allow_inf_nan=False)
    rows: int = Field(ge=1, le=32)
    evaluations: int = Field(ge=1, le=128)
    repetitions: Literal[20]
    repeatable: Literal[True]
    batch_p50_ms: float = Field(ge=0, le=5000, allow_inf_nan=False)
    batch_p95_ms: float = Field(ge=0, le=5000, allow_inf_nan=False)
    batch_cpu_mean_ms: float = Field(ge=0, allow_inf_nan=False)
    process_peak_rss_bytes: int | None = Field(gt=0, le=2**53 - 1)

    @model_validator(mode="after")
    def consistent(self):
        require(self.batch_p50_ms <= self.batch_p95_ms, "invalid quantiles")
        if self.target == "diag_known_issue":
            require(
                self.rows <= self.evaluations <= 64 * self.rows, "invalid catalog count"
            )
        else:
            require(self.rows == self.evaluations, "invalid workload")
        return self


class Measurement(Sample):
    protocol: Literal["cpu-batch-v1"]


Duration = Annotated[float, Field(ge=0, le=5000, allow_inf_nan=False)]


class Stages(Strict):
    prepare: Duration
    verify: Duration
    score: Duration
    output: Duration
    recheck: Duration


class RequestMeasurement(Sample):
    protocol: Literal["cpu-request-v1"]
    mean_ms: Duration
    stages_ms: Stages
    groups: int = Field(ge=1, le=32)

    @model_validator(mode="after")
    def consistent_stages(self):
        require(
            math.isclose(
                sum(self.stages_ms.model_dump().values()), self.mean_ms, abs_tol=1e-9
            )
            and self.groups <= self.rows
            and (self.target != "linear" or self.rows == self.groups)
            and (self.target not in reg.DIAGNOSTICS or self.groups == 1),
            "invalid request stages",
        )
        return self


REPORT = TypeAdapter(Measurement | RequestMeasurement)


def hardware():
    arch = platform.machine()
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = None
    return {
        "node": "local-cpu",
        "arch": arch if arch in ("x86_64", "aarch64") else "other",
        "available_cpus": count,
    }


def binding(ns, model, method):
    check = model["evaluation"]
    return {
        "scope": ns,
        "comparison": check["comparison"],
        "report_digest": check["report_digest"],
        "model": model["id"],
        "model_version": model["version"],
        "digest": model["digest"],
        "environment": model["environment"],
        "target": method,
    }


def record(reader, pid, method, rows):
    # No report import. Only this process can supply the measured values.
    from . import lab_release as release
    from .store import Store

    reader.assert_current()
    with release.snapshot(reader):
        original = release.evidence(reader, pid, method)
    node = hardware()
    values = release.benchmark(reader, pid, method, rows)
    values["protocol"] = "cpu-batch-v1"
    values["evaluations"] = (
        sum(len(row["issues"]) for row in rows)
        if method == "diag_known_issue"
        else len(rows)
    )
    writer = Store(reader.cfg, existing=True)
    try:
        with writer.lock("lab-measurement", shared=True):
            receipt = persist(reader, writer, pid, method, original, node, values)
            return {
                k: v for k, v in receipt.items() if k not in ("protocol", "evaluations")
            }
    finally:
        writer.db.close()


def persist(reader, writer, pid, method, original, node, values):
    """The owner holds the measurement lock. Never accept imported reports."""
    from . import lab_release as release

    ns, model, train, test, _, _ = original
    identity = binding(ns, model, method)
    schema = (
        RequestMeasurement if values["protocol"] == "cpu-request-v1" else Measurement
    )
    require(
        all(identity[key] == values[key] for key in ("model", "digest", "target"))
        and node == hardware(),
        "changed benchmark",
    )
    measured_at = time.time()
    with writer.transaction():
        reader.assert_current()
        writer.assert_current()
        require(original == release.evidence(writer, pid, method), "changed benchmark")
        release.verify(writer, pid, model)
        key = identity["comparison"]
        version = writer.db.execute(
            "SELECT coalesce(max(version),0)+1 FROM lab_objects WHERE scope=? AND kind=? AND id=?",
            (ns, KIND, key),
        ).fetchone()[0]
        report = schema.model_validate(
            values
            | identity
            | node
            | {
                "version": version,
                "measured_at": measured_at,
            }
        )
        data = reg.encode(report.model_dump())
        require(len(data) <= MAX_BYTES, "measurement too large")
        digest = reg.put(writer.root, ns, data)
        reg.register(
            writer,
            pid,
            ns,
            KIND,
            {"id": key, "version": version, "digest": digest, "status": "RECORDED"},
        )
        writer.assert_current()
        require(time.time() < min(train["expires"], test["expires"]), "expired grant")
    # A non-cooperating replacement must not receive a successful receipt.
    writer.assert_current()
    return values | {
        "comparison": key,
        "measurement_version": version,
        "measurement_digest": digest,
    }


def latest(e, ns, model, method):
    """Only the newest measurement of this exact assessment, never an older fallback."""
    identity = binding(ns, model, method)
    row = e.db.execute(
        """SELECT version,digest,body FROM lab_objects
        WHERE scope=? AND kind=? AND id=? ORDER BY version DESC LIMIT 1""",
        (ns, KIND, identity["comparison"]),
    ).fetchone()
    if not row:
        return None
    version, digest, body = row
    expected = {
        "id": identity["comparison"],
        "version": version,
        "digest": digest,
        "status": "RECORDED",
    }
    require(body == reg.encode(expected).decode(), "invalid measurement metadata")
    raw = reg.regular(reg.path_for(e.root, ns, digest, create=False), MAX_BYTES)
    require(reg.sha(raw) == digest, "damaged measurement")
    report = REPORT.validate_json(raw)
    fields = report.model_dump()
    require(
        raw == reg.encode(fields)
        and report.version == version
        and all(fields[k] == v for k, v in identity.items()),
        "unbound measurement",
    )
    # The source evaluation is a separate immutable artifact. An intact
    # measurement cannot stand in for a missing or damaged comparison.
    assessed = reg.regular(
        reg.path_for(e.root, ns, identity["report_digest"], create=False), 65536
    )
    require(reg.sha(assessed) == identity["report_digest"], "damaged comparison")
    return report.model_dump(exclude={"scope"}) | {"measurement_digest": digest}


def attach(e, pid, ns, active, comparisons):
    """Bounded, control-only projection. No inference and no loading of weights."""
    from . import lab_release as release

    cards = {c["id"]: c for c in comparisons if c["status"] == "PASSED"}
    for method, model in active.items():
        check = model.get("evaluation", {})
        card = cards.get(check.get("comparison"))
        if (
            not card
            or card["model"] != model["id"]
            or card["digest"] != check.get("report_digest")
        ):
            continue
        try:
            version = e.db.execute("PRAGMA data_version").fetchone()[0]
            with release.snapshot(e):
                scope, current, train, test, _, comparison = release.evidence(
                    e, pid, method
                )
                report = comparison["report"]
                require(
                    ns == scope
                    and current == model
                    and comparison["digest"] == card["digest"]
                    and reg.sha(reg.encode(report)) == card["digest"]
                    and report["weights"] == model["digest"]
                    and report["environment"] == model["environment"]
                    and report.get("assessment_epoch") == model.get("assessment_epoch")
                    and report["training_digest"] == train["digest"]
                    and report["test_digest"] == test["digest"],
                    "changed release",
                )
                sample = latest(e, ns, model, method)
            e.assert_current()
            require(
                e.db.execute("PRAGMA data_version").fetchone()[0] == version
                and time.time() < min(train["expires"], test["expires"]),
                "stale measurement",
            )
            if sample:
                card["inference"] = sample
            else:
                card["inference_state"] = "NOT_RECORDED"
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, OverflowError):
            card["inference_state"] = "UNAVAILABLE"

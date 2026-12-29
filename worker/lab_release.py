"""Owner-only offline promotion of numeric models. No agent, file or command tools."""

import argparse
import json
import math
import secrets
import sqlite3
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import (
    classifier_trial,
    lab_cpu,
    lab_diagnostics,
    lab_exposure,
    lab_extract,
    lab_jobs,
    lab_pilots,
)
from . import lab_registry as reg
from .policy import CONFIG, require

# Trusted administrator installs only a public, project-specific review key.
PUBLIC = CONFIG.parent / "lab-reviewers"


def reviewer(ns):
    return review_key(PUBLIC, ns)


def review_key(directory, ns):
    require(
        directory.resolve() == directory and not directory.stat().st_mode & 0o022,
        "unsafe trust root",
    )
    key = reg.regular(directory / (ns + ".pub"), 128)
    require(len(key) == 32, "invalid review key")
    return key


def weights(e, ns, model):
    require(
        model["format"] == "linear-v1"
        and model["environment"] == lab_jobs.environment(),
        "incompatible build",
    )
    obj = json.loads(
        reg.read(e.root, ns, model["digest"]), object_pairs_hook=reg.unique
    )
    require(
        set(obj) == {"format", "weights"}
        and obj["format"] == "linear-v1"
        and 2 <= len(obj["weights"]) == model["parameters"] <= 129
        and all(type(x) in (float, int) and math.isfinite(x) for x in obj["weights"]),
        "unsafe weights",
    )
    return obj["weights"]


def eligible_metadata(e, pid, model, *, serving):
    require(model.get("format") == "linear-v1", "offline adapter")
    ns = reg.scope(e, pid)
    run = lab_jobs.get(e, model["id"])
    data = reg.allowed(e, run)
    require(
        run["scope"] == ns
        and run["status"] == "COMPLETED"
        and run["project"] == pid
        and run["dataset"] == model["dataset"]
        and run["version"] == model["dataset_version"]
        and run["method"] == model["architecture"]
        and run["environment"] == model["environment"]
        and run["digest"] == model["source"]
        and (not serving or "serve" in data["purposes"]),
        "inference rights required",
    )
    return ns, data


def eligible(e, pid, model, *, serving=True):
    ns, data = eligible_metadata(e, pid, model, serving=serving)
    require(reg.read(e.root, ns, data["digest"]), "missing source")
    return data


def identity(model):
    return [model["id"], model["digest"]] if model else [None, None]


def extraction(train):
    return train.get("benchmark", {}).get("target") == lab_extract.TARGET


def inputs(e, pid, ns, id, dataset, version):
    model = reg.fetch(e, ns, "model", id, 1)
    require(model["status"] == "CANDIDATE", "candidate required")
    train = eligible(e, pid, model, serving=False)
    test = reg.permissions(reg.fetch(e, ns, "dataset", dataset, version))
    # An offline extractor is never compared to a serving category classifier.
    target = train.get("benchmark", {}).get("target")
    slot = target if target in reg.DIAGNOSTICS else model["architecture"]
    old = None if extraction(train) else active(e, ns, slot)
    return model, train, test, old


def evaluate(e, pid, id, dataset, version, *, declare=False, plan=None):
    """Run only on the owner CLI. Keep scoring out of SQLite's write lock."""
    with e.lock("lab-measurement", shared=True):
        e.assert_current()
        return _evaluate(e, pid, id, dataset, version, declare=declare, plan=plan)


def _evaluate(e, pid, id, dataset, version, *, declare, plan):
    ns = reg.scope(e, pid)
    require(not declare or plan is None, "conflicting request")
    current = reg.fetch(e, ns, "model", id, 1)
    if current["status"] in {"VALIDATED", "SHADOW", "APPROVED"}:
        with e.transaction():
            require(
                reg.scope(e, pid) == ns and reg.fetch(e, ns, "model", id, 1) == current,
                "candidate changed",
            )
            check = current["evaluation"]
            require(
                not declare and (plan is None or plan == check.get("trial_digest")),
                "invalid classifier receipt",
            )
            require(
                (check["dataset"], check["version"]) == (dataset, version),
                "reassessment required",
            )
            verify(e, pid, current)
            row = reg.fetch(e, ns, "comparison", check["comparison"], 1)
            if "trial" in row["report"]:
                classifier_trial.check_expiry(e, ns, row["report"])
            return row["report"] | {"id": row["id"], "digest": row["digest"]}
    captured = inputs(e, pid, ns, id, dataset, version)
    model, train, test, old = captured
    w = weights(e, ns, model)
    extract = extraction(train)
    if extract:
        require(
            model["architecture"] == "linear"
            and set(train["purposes"]) == {"train", "evaluate"},
            "offline only",
        )
    diagnostic = train.get("benchmark", {}).get("target") in reg.DIAGNOSTICS
    stamp = (
        lab_diagnostics.stamp
        if diagnostic
        else lab_extract.stamp
        if extract
        else lab_pilots.stamp
    )
    rows = lab_pilots.holdout(e, ns, model, train, test, w)
    if diagnostic:
        contract = reg.Benchmark.model_validate(train["benchmark"])
        lab_diagnostics.validate(contract, model["architecture"], rows)
    previous = None
    if old:
        previous = verify(e, pid, old)
        lab_pilots.holdout(e, ns, old, eligible(e, pid, old), test, previous)
    active_id, active_digest = identity(old)
    binding = {
        "model": id,
        "weights": model["digest"],
        "training": train["id"],
        "training_version": train["version"],
        "training_digest": train["digest"],
        "dataset": dataset,
        "version": version,
        "test_digest": test["digest"],
        "benchmark": test["benchmark"],
        "active_id": active_id,
        "active_digest": active_digest,
        "algorithm": stamp(),
        "assessment_epoch": model.get("assessment_epoch"),
        "environment": model["environment"],
    }

    def recheck():
        e.assert_current()
        require(
            ns == reg.scope(e, pid)
            and inputs(e, pid, ns, id, dataset, version) == captured,
            "inputs changed",
        )
        if old:
            verify(e, pid, old)
        weights(e, ns, model)
        reg.read(e.root, ns, test["digest"])
        require(stamp() == binding["algorithm"], "scorer changed")

    if classifier_trial.applies(train):
        contract_plan, obj = classifier_trial.registration(
            e, pid, ns, binding, captured, rows, declare=declare, expected=plan
        )
        receipt = classifier_trial.reference(contract_plan, obj)
        if declare:
            return receipt | {
                "status": obj["status"],
                "samples": contract_plan["samples"],
                "groups": contract_plan["groups"],
                "criteria": contract_plan["criteria"],
            }
        binding = binding | {"trial": receipt}
        lease = classifier_trial.execution(e, pid, ns, contract_plan, obj, recheck)
    else:
        require(not declare and plan is None, "not a category classifier")
        lease = nullcontext()
    ranking = model["architecture"] == "rerank"
    confirm = ranking and "serve" in train["purposes"]
    if confirm:
        tags = sorted(
            classifier_trial.tokens(ns, test, rows) + [classifier_trial.marker(test)]
        )
        binding["rank_claims"] = reg.sha(reg.encode(tags))
    with lease as trial:
        key = reg.sha(reg.encode(binding))
        cached = e.db.execute(
            "SELECT 1 FROM lab_objects WHERE scope=? AND kind='comparison' AND id=?",
            (ns, key),
        ).fetchone()
        if trial:
            require(
                bool(cached) == (trial["status"] == "RECORDED"),
                "missing or duplicate comparison",
            )
        if not cached:
            if ranking:
                if confirm:
                    lab_exposure.prepare(e, pid, ns, "rerank")
                with e.transaction():
                    recheck()
                    if confirm:
                        classifier_trial.reserve_ranking(e, ns, tags, key)
                    else:
                        classifier_trial.expose(e, ns, test, rows)
            cpu_start = time.process_time_ns()
            if diagnostic:
                outcome = lab_diagnostics.compare(rows, contract, w, previous)
            elif extract:
                outcome = lab_extract.compare(rows, w)
            else:
                outcome = lab_pilots.compare(
                    rows,
                    model["architecture"],
                    test["benchmark"]["target"],
                    w,
                    previous,
                )
            report = binding | outcome | {"created": time.time()}
            report.update(
                cpu_ms=(time.process_time_ns() - cpu_start) / 1e6,
                process_peak_rss_bytes=process_peak_rss(),
            )
        with e.transaction():
            recheck()
            if confirm:
                classifier_trial.check_ranking(e, ns, key, binding["rank_claims"])
            if (
                cached
                or e.db.execute(
                    "SELECT 1 FROM lab_objects WHERE scope=? AND kind='comparison' AND id=?",
                    (ns, key),
                ).fetchone()
            ):
                saved = reg.fetch(e, ns, "comparison", key, 1)
                require(
                    reg.read(e.root, ns, saved["digest"]) == reg.encode(saved["report"])
                    and all(saved["report"].get(k) == v for k, v in binding.items()),
                    "invalid report",
                )
                if trial:
                    classifier_trial.verify(e, ns, saved)
                    classifier_trial.check_expiry(e, ns, binding)
                return saved["report"] | {"id": key, "digest": saved["digest"]}
            digest = reg.put(e.root, ns, reg.encode(report))
            obj = {
                "id": key,
                "version": 1,
                "digest": digest,
                "status": outcome["status"],
                "created": report["created"],
                "report": report,
            }
            reg.register(e, pid, ns, "comparison", obj)
            if trial:
                classifier_trial.finish(e, pid, ns, trial, obj)
                classifier_trial.verify(e, ns, obj)
            if (
                not extract
                and outcome["status"] == "PASSED"
                and "serve" in train["purposes"]
            ):
                model.update(
                    evaluation={
                        **({"rank_claims": binding["rank_claims"]} if confirm else {}),
                        **({"slot": contract.target} if diagnostic else {}),
                        **({"trial_digest": trial["digest"]} if trial else {}),
                        "dataset": dataset,
                        "version": version,
                        "digest": test["digest"],
                        "comparison": key,
                        "report_digest": digest,
                        "active_id": active_id,
                        "active_digest": active_digest,
                    },
                    status="VALIDATED",
                )
                persist(e, pid, ns, model)
            if trial:
                classifier_trial.check_expiry(e, ns, binding)
        return report | {"id": key, "digest": digest}


def check_report(e, ns, model):
    check = model["evaluation"]
    require(check.get("comparison"), "fresh paired comparison required")
    row = reg.fetch(e, ns, "comparison", check["comparison"], 1)
    report = row["report"]
    if "trial" in report or "trial_digest" in check:
        require(
            report.get("trial", {}).get("digest") == check.get("trial_digest")
            and "trial" in report,
            "plan mismatch",
        )
        classifier_trial.verify(e, ns, row)
    target = report["benchmark"]["target"]
    diagnostic = target in reg.DIAGNOSTICS
    if target in classifier_trial.CATEGORIES and model["status"] in {
        "VALIDATED",
        "SHADOW",
        "APPROVED",
    }:
        require("trial" in report, "reassessment required")
    if target == "fusion_relevance" and model["status"] in {
        "VALIDATED",
        "SHADOW",
        "APPROVED",
    }:
        require(
            report.get("rank_claims")
            and report["rank_claims"] == check.get("rank_claims"),
            "reassessment required",
        )
        classifier_trial.check_ranking(e, ns, row["id"], report["rank_claims"])
    expected_slot = target if diagnostic else model["architecture"]
    stamp = lab_diagnostics.stamp if diagnostic else lab_pilots.stamp
    require(
        lab_pilots.slot(model) == expected_slot
        and report["target"] == target
        and row["digest"] == check["report_digest"]
        and row["status"] == report["status"] == "PASSED"
        and reg.read(e.root, ns, row["digest"]) == reg.encode(report)
        and report["assessment_epoch"] == model.get("assessment_epoch")
        and report["training"] == model["dataset"]
        and report["training_version"] == model["dataset_version"]
        and report["benchmark"]
        == reg.fetch(e, ns, "dataset", model["dataset"], model["dataset_version"]).get(
            "benchmark"
        )
        and report["benchmark"]
        == reg.fetch(e, ns, "dataset", check["dataset"], check["version"]).get(
            "benchmark"
        )
        and report["model"] == model["id"]
        and report["weights"] == model["digest"]
        and report["training_digest"] == model["source"]
        and report["test_digest"] == check["digest"]
        and report["dataset"] == check["dataset"]
        and report["version"] == check["version"]
        and report["active_id"] == check["active_id"]
        and report["active_digest"] == check["active_digest"]
        and report["algorithm"] == stamp(),
        "invalid or stale paired comparison",
    )


def challenge(ns, model):
    require(model.get("format") == "linear-v1", "offline adapter")
    return reg.encode(
        {
            "action": "independent-review-for-private-linear-inference-v1",
            "scope": ns,
            **{
                k: model[k]
                for k in (
                    "id",
                    "version",
                    "digest",
                    "source",
                    "dataset",
                    "dataset_version",
                    "architecture",
                    "environment",
                    "evaluation",
                    "shadow",
                )
            },
        }
    )


def persist(e, pid, ns, model):
    require(reg.scope(e, pid) == ns, "wrong binding")
    e.db.execute(
        "UPDATE lab_objects SET body=? WHERE scope=? AND kind='model' AND id=? AND version=1",
        (reg.encode(model).decode(), ns, model["id"]),
    )
    reg.event(e, pid, ns, "model", model)


def verify(e, pid, model):
    ns = reg.scope(e, pid)
    eligible(e, pid, model)
    w = weights(e, ns, model)
    check_report(e, ns, model)
    check = model["evaluation"]
    if model["status"] in {"VALIDATED", "SHADOW", "APPROVED"}:
        require(
            lab_pilots.same_active(model, active(e, ns, lab_pilots.slot(model))),
            "active model changed",
        )
    test = reg.permissions(
        reg.fetch(e, ns, "dataset", check["dataset"], check["version"])
    )
    require(
        test["evaluate"] and not test["train"] and test["digest"] == check["digest"],
        "evaluation withdrawn",
    )
    reg.read(e.root, ns, test["digest"])
    if model["status"] in {"APPROVED", "ACTIVE", "RETIRED"}:
        key = reviewer(ns)
        require(reg.sha(key) == model["reviewer"], "review authority changed")
        Ed25519PublicKey.from_public_bytes(key).verify(
            bytes.fromhex(model["signature"]), challenge(ns, model)
        )
    return w


def active_slots(e, ns):
    # One bounded read for the dashboard. Never guess which duplicate is live.
    current = {}
    for row in e.db.execute(
        """SELECT body FROM lab_objects WHERE scope=? AND kind='model'
           AND json_extract(body,'$.status')='ACTIVE' LIMIT ?""",
        (ns, 3 + len(reg.DIAGNOSTICS)),
    ):
        model = json.loads(row[0])
        key = lab_pilots.slot(model)
        require(
            key in ("linear", "rerank", *reg.DIAGNOSTICS) and key not in current,
            "ambiguous active slot",
        )
        current[key] = model
    return current


def active(e, ns, method):
    return active_slots(e, ns).get(method)


def transition(e, pid, id, action, digest, *, signature=None, confirmed=False):
    ns = reg.scope(e, pid)
    with e.transaction():
        model = reg.fetch(e, ns, "model", id, 1)
        require(model["digest"] == digest, "model changed")
        status = model["status"]
        if (
            action == "reassess"
            and confirmed
            and status in {"VALIDATED", "SHADOW", "APPROVED"}
        ):
            for field in ("evaluation", "signature", "reviewer", "shadow"):
                model.pop(field, None)
            model.update(
                status="CANDIDATE",
                safety="UNREVIEWED",
                assessment_epoch=secrets.token_hex(16),
            )
        elif action == "reject":
            require(
                confirmed and status not in ("ACTIVE", "RETIRED", "REJECTED"),
                "decision denied",
            )
            model.update(status="REJECTED")
        elif action == "shadow" and status == "VALIDATED":
            w = verify(e, pid, model)
            start = time.perf_counter_ns()
            prob = lab_cpu.prob(w, [0.0] * (len(w) - 1))
            require(math.isfinite(prob), "warmup failed")
            model.update(
                status="SHADOW",
                shadow={
                    "nonce": secrets.token_hex(16),
                    "warmup_ns": time.perf_counter_ns() - start,
                    "at": int(time.time()),
                },
            )
        elif action == "approve" and status == "SHADOW" and signature:
            verify(e, pid, model)
            key = reviewer(ns)
            Ed25519PublicKey.from_public_bytes(key).verify(
                signature, challenge(ns, model)
            )
            model.update(
                status="APPROVED",
                safety="INDEPENDENT_REVIEW",
                signature=signature.hex(),
                reviewer=reg.sha(key),
            )
        elif action == "activate" and status == "APPROVED" and confirmed:
            verify(e, pid, model)
            old = active(e, ns, lab_pilots.slot(model))
            check = model["evaluation"]
            require(
                identity(old) == [check["active_id"], check["active_digest"]],
                "active model changed",
            )
            if old:
                verify(e, pid, old)
                old.update(status="RETIRED", deployment="OFFLINE")
                persist(e, pid, ns, old)
            model.update(
                status="ACTIVE",
                deployment="LOCAL_NUMERIC_ONLY",
                previous=old["id"] if old else None,
            )
        elif action == "rollback" and status == "ACTIVE" and confirmed:
            model.update(status="RETIRED", deployment="OFFLINE")
            if model.get("previous"):
                old = reg.fetch(e, ns, "model", model["previous"], 1)
                require(
                    old["status"] == "RETIRED"
                    and old["architecture"] == model["architecture"]
                    and lab_pilots.slot(old) == lab_pilots.slot(model)
                    and lab_pilots.same_active(model, old),
                    "unknown predecessor",
                )
                verify(e, pid, old)
                old.update(status="ACTIVE", deployment="LOCAL_NUMERIC_ONLY")
                persist(e, pid, ns, old)
        elif action == "disable" and status == "ACTIVE" and confirmed:
            model.update(status="RETIRED", deployment="OFFLINE")
        else:
            raise ValueError("transition denied")
        persist(e, pid, ns, model)
        return model["status"]


MAX_ROWS = 32
MAX_INPUT = 8192
MAX_BATCH = 65536
MAX_SCORES = 128


def validate_batch(method, rows):
    require(type(rows) is list and 1 <= len(rows) <= MAX_ROWS, "invalid batch size")
    cost = 2
    count = 0
    for row in rows:
        encoded = json.dumps(
            row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        require(len(encoded) <= MAX_INPUT, "oversized row")
        cost += len(encoded)
        if method == "diag_known_issue":
            require(
                type(row) is dict and type(row.get("issues")) is dict, "invalid catalog"
            )
            count += len(row["issues"])
        else:
            count += 1
    require(
        cost + len(rows) - 1 <= MAX_BATCH and count <= MAX_SCORES, "oversized batch"
    )


@contextmanager
def snapshot(e):
    # A deferred, read-only snapshot lets SQLite WAL writers revoke a grant
    # while we read the signed artifacts. Never nest in a caller's old view.
    require(not e.db.in_transaction, "fresh connection required")
    e.db.execute("BEGIN")
    try:
        yield
    finally:
        e.db.rollback()


def evidence(e, pid, method):
    ns = reg.scope(e, pid)
    model = active(e, ns, method)
    require(
        model and model["status"] == "ACTIVE" and lab_pilots.slot(model) == method,
        "no eligible model or invalid input",
    )
    check = model["evaluation"]
    train = reg.permissions(
        reg.fetch(e, ns, "dataset", model["dataset"], model["dataset_version"])
    )
    test = reg.permissions(
        reg.fetch(e, ns, "dataset", check["dataset"], check["version"])
    )
    require(
        train["train"]
        and train["evaluate"]
        and "serve" in train["purposes"]
        and test["evaluate"]
        and not test["train"],
        "inference rights required",
    )
    return (
        ns,
        model,
        train,
        test,
        lab_jobs.get(e, model["id"]),
        reg.fetch(e, ns, "comparison", check["comparison"], 1),
    )


def _score(method, row, contract, weights, binding):
    if method in reg.DIAGNOSTICS:
        require(method == contract.target, "wrong target")
        binding = binding | {"target": method, "advisory": True}
        if method == "diag_known_issue":
            return binding | lab_diagnostics.match_issues(contract, row, weights)
        features = lab_diagnostics.observe(contract, row)
        require(len(features) == len(weights) - 1, "wrong target")
        return binding | {
            "score": lab_cpu.prob(weights, features),
            "rule": lab_diagnostics.rule(method, features),
        }
    require(
        type(row) is list
        and len(row) == len(weights) - 1
        and all(
            type(v) in (int, float) and math.isfinite(v) and abs(v) <= 100 for v in row
        ),
        "no eligible model or invalid input",
    )
    lab_pilots.validate(contract, method, [("test", "inference", row, 0)])
    return binding | {"score": lab_cpu.prob(weights, row)}


def predict_batch(e, pid, method, rows):
    """One bounded model snapshot. Publish no rows if the binding changes."""
    return _checked_batch(e, pid, method, rows)


def _checked_batch(e, pid, method, rows, *, request=None, expected=None):
    validate_batch(method, rows)
    e.assert_current()
    with snapshot(e):
        captured = evidence(e, pid, method)
        require(expected is None or expected == captured, "admitted model changed")
        _, model, train, _, _, _ = captured
        w = verify(e, pid, model)
        contract = reg.Benchmark.model_validate(train["benchmark"])
    binding = {"model": model["id"], "digest": model["digest"]}
    if request is not None:
        require(request.contract == contract, "request contract changed")
        request.verified = time.perf_counter_ns()
    scores = [_score(method, x, contract, w, binding) for x in rows]
    if request is not None:
        request.scored = time.perf_counter_ns()
        scores = request.encode(scores)
        request.encoded = time.perf_counter_ns()
    recheck(e, pid, method, captured)
    return scores


def recheck(e, pid, method, captured):
    ns, model, train, test, _, _ = captured
    # Artifacts and the local reviewer are outside SQLite. Recheck their
    # content addresses independently of any database change notification.
    for digest in (
        train["digest"],
        test["digest"],
        model["digest"],
        model["evaluation"]["report_digest"],
    ):
        reg.read(e.root, ns, digest)
    require(
        reg.sha(reviewer(ns)) == model["reviewer"]
        and lab_jobs.environment() == model["environment"],
        "review or runtime changed",
    )
    stamp = lab_diagnostics.stamp if method in reg.DIAGNOSTICS else lab_pilots.stamp
    require(stamp() == captured[5]["report"]["algorithm"], "scorer changed")

    # A writer can commit after the first SELECT has pinned the WAL snapshot.
    # Compare versions outside that transaction on the same connection. Retry
    # only the final short read, never the prediction or a failed grant check.
    for _ in range(3):
        version = e.db.execute("PRAGMA data_version").fetchone()[0]
        with snapshot(e):
            require(evidence(e, pid, method) == captured, "prediction binding changed")
        if e.db.execute("PRAGMA data_version").fetchone()[0] == version:
            e.assert_current()
            require(
                time.time() < min(train["expires"], test["expires"]), "expired grant"
            )
            return
    raise ValueError("unstable prediction binding")


def predict(e, pid, method, x):
    return predict_batch(e, pid, method, [x])[0]


def process_peak_rss():
    # Linux ru_maxrss may carry over the launcher's resident size across
    # exec. VmHWM describes the current process image. Never guess its units.
    if sys.platform.startswith("linux"):
        try:
            with Path("/proc/self/status").open(
                encoding="ascii", errors="replace"
            ) as status:
                for line in status:
                    if line.startswith("VmHWM:"):
                        _, size, unit = line.split()
                        if unit == "kB" and size.isdecimal():
                            return int(size) * 1024
        except (OSError, ValueError):
            pass
    return None


def benchmark(e, pid, method, rows):
    """Owner-only repeatability check. No row, prediction or sample is persisted."""
    from statistics import median

    started = time.monotonic()
    expected = predict_batch(e, pid, method, rows)
    times = []
    cpu = time.process_time_ns()
    for _ in range(20):
        require(time.monotonic() - started < 5, "benchmark budget exhausted")
        before = time.perf_counter_ns()
        actual = predict_batch(e, pid, method, rows)
        times.append((time.perf_counter_ns() - before) / 1e6)
        require(actual == expected, "non-repeatable prediction")
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    require(time.monotonic() - started < 5, "benchmark budget exhausted")
    return {
        "model": expected[0]["model"],
        "digest": expected[0]["digest"],
        "target": method,
        "rows": len(rows),
        "repetitions": len(times),
        "repeatable": True,
        "batch_p50_ms": median(times),
        "batch_p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
        "batch_cpu_mean_ms": cpu_ms / len(times),
        "process_peak_rss_bytes": process_peak_rss(),
    }


def main():
    from . import lab_measurements
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser(description="Private CPU scorer only")
    parser.add_argument("project")
    parser.add_argument(
        "action",
        choices=[
            "evaluate",
            "plan-classifier",
            "shadow",
            "challenge",
            "approve",
            "activate",
            "rollback",
            "disable",
            "reject",
            "reassess",
            "predict",
            "predict-batch",
            "benchmark",
            "record-benchmark",
            "request",
            "record-request",
        ],
    )
    parser.add_argument("id", help="model id or method for prediction")
    parser.add_argument("--digest")
    parser.add_argument("--dataset")
    parser.add_argument("--plan", help="registered Pilot A digest")
    parser.add_argument("--version", type=int)
    parser.add_argument("--signature", type=Path)
    a = parser.parse_args()
    try:
        read_actions = {
            "predict": predict,
            "predict-batch": predict_batch,
            "benchmark": benchmark,
            "record-benchmark": lab_measurements.record,
        }
        if a.action in {"request", "record-request"}:
            from . import lab_requests

            raw = sys.stdin.buffer.read(MAX_BATCH + 1)
            require(len(raw) <= MAX_BATCH, "oversized request")
            e = Store(load(), read_only=True)
            try:
                result = lab_requests.run(
                    e, a.project, a.id, raw, record=a.action == "record-request"
                )
            finally:
                e.db.close()
            sys.stdout.buffer.write(result + b"\n")
            return
        if a.action in read_actions:
            limit = MAX_INPUT if a.action == "predict" else MAX_BATCH
            raw = sys.stdin.buffer.read(limit + 1)
            require(len(raw) <= limit, "oversized prediction")
            x = json.loads(raw, object_pairs_hook=reg.unique)
            e = Store(load(), read_only=True)
            try:
                result = read_actions[a.action](e, a.project, a.id, x)
            finally:
                e.db.close()
            print(json.dumps(result, allow_nan=False))
            return
        e = Store(load())
        if a.action == "challenge":
            ns = reg.scope(e, a.project)
            model = reg.fetch(e, ns, "model", a.id, 1)
            require(model["status"] == "SHADOW", "shadow required")
            verify(e, a.project, model)
            sys.stdout.buffer.write(challenge(ns, model))
            return
        elif a.action in {"evaluate", "plan-classifier"}:
            result = evaluate(
                e,
                a.project,
                a.id,
                a.dataset,
                a.version,
                declare=a.action == "plan-classifier",
                plan=a.plan,
            )
        else:
            confirm = False
            if a.action in {"activate", "rollback", "reject", "disable", "reassess"}:
                require(sys.stdin.isatty(), "terminal confirmation required")
                confirm = input("Confirm model digest: ") == a.digest
            result = transition(
                e,
                a.project,
                a.id,
                a.action,
                a.digest,
                confirmed=confirm,
                signature=reg.regular(a.signature, 64) if a.signature else None,
            )
        print(json.dumps(result, allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        InvalidSignature,
        sqlite3.Error,
        OSError,
        RuntimeError,
        OverflowError,
        RecursionError,
    ):
        parser.error("release requirements not met")


if __name__ == "__main__":
    main()

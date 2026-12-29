"""Owner-supplied observations only. Diagnostic scores never control execution."""

import json
import math
import re
import time

from . import lab_cpu, lab_pilots
from . import lab_registry as reg
from .policy import require

TARGETS = reg.DIAGNOSTICS
ORIGINS = ("cli", "worker", "scheduler", "test")
FLAGS = (
    "auth_signal",
    "quota_signal",
    "rate_limit_signal",
    "network_signal",
    "deadline_exceeded",
    "kill_signal",
    "traceback_header",
    "structured_record",
    "exact_signature",
    "oom_event",
    "enospc",
    "stack_frames",
    "same_component",
)
RATIOS = (
    "elapsed_fraction",
    "memory_pressure",
    "storage_pressure",
    "retry_fraction",
    "frame_fraction",
    "signature_overlap",
)
SCHEMA = {"version": 1, "one_hot": ORIGINS, "flags": FLAGS, "ratios": RATIOS}
FEATURES = reg.sha(reg.encode(SCHEMA))


def validate(contract, method, rows):
    require(
        method == "linear"
        and contract.target in TARGETS
        and contract.features_sha256 == FEATURES,
        "diagnostic schema mismatch",
    )
    groups = set()
    for _, group, x, _ in rows:
        require(group not in groups, "one row per independent incident required")
        groups.add(group)
        require(
            len(x) == len(ORIGINS) + len(FLAGS) + len(RATIOS)
            and all(
                type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in x
            )
            and set(x[: -len(RATIOS)]) <= {0, 1}
            and sum(x[: len(ORIGINS)]) == 1,
            "invalid diagnostic observation",
        )


def observe(contract, value):
    """Build the same numeric row at import preparation and at private inference."""
    require(
        type(value) is dict
        and set(value) == {"benchmark", "origin", "flags", "ratios"}
        and reg.encode(value["benchmark"]) == reg.encode(contract.model_dump()),
        "wrong diagnostic contract",
    )
    origin, flags, ratios = value["origin"], value["flags"], value["ratios"]
    require(
        origin in ORIGINS
        and type(flags) is dict
        and set(flags) == set(FLAGS)
        and type(ratios) is dict
        and set(ratios) == set(RATIOS),
        "unknown or missing observations",
    )
    x = (
        [int(origin == k) for k in ORIGINS]
        + [flags[k] for k in FLAGS]
        + [ratios[k] for k in RATIOS]
    )
    validate(contract, "linear", [("test", "inference", x, 0)])
    return x


def rule(target, x):
    # A kill alone, even from the scheduler, is not proof of OOM.
    return int(x[len(ORIGINS) + TARGETS.index(target)])


def metrics(rows, target, weights):
    tp = tn = fp = fn = 0
    bins = [[0, 0.0, 0] for _ in range(10)]
    for _, _, x, y in rows:
        if weights is None:
            decision = rule(target, x)
        else:
            p = lab_cpu.prob(weights, x)
            require(math.isfinite(p), "nonfinite score")
            bucket = bins[min(9, int(p * 10))]
            bucket[0] += 1
            bucket[1] += p
            bucket[2] += y
            decision = p >= 0.5
        tp += int(decision and y)
        fp += int(decision and not y)
        tn += int(not decision and not y)
        fn += int(not decision and y)
    if weights is not None:
        return lab_cpu.score(weights, rows, "linear") | {
            "ece": sum(abs(pred - actual) for _, pred, actual in bins) / len(rows),
        }
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def compare(rows, contract, weights, previous):
    start = time.perf_counter_ns()
    validate(contract, "linear", rows)
    require(
        rows
        and all(
            len(w) == 1 + len(rows[0][2]) for w in (weights, previous) if w is not None
        ),
        "wrong diagnostic dimensions",
    )
    target = contract.target
    base = metrics(rows, target, None)
    candidate = metrics(rows, target, weights)
    incumbent = metrics(rows, target, previous) if previous is not None else None
    status, reason = "PASSED", "passed"
    positives = sum(r[-1] for r in rows)
    if min(positives, len(rows) - positives) < lab_pilots.MIN_GROUPS:
        status, reason = "INCONCLUSIVE", "insufficient_incidents"
    elif (
        candidate["loss"] > math.log(2)
        or candidate["f1"] <= base["f1"]
        or any(candidate[k] > base[k] for k in ("fp", "fn"))
    ):
        status, reason = "NOT_IMPROVED", "signal_not_beaten"
    elif incumbent is not None and (
        candidate["f1"] < incumbent["f1"]
        or any(
            candidate[k] > incumbent[k] for k in ("fp", "fn", "brier", "loss", "ece")
        )
        or (
            candidate["f1"] == incumbent["f1"]
            and candidate["loss"] >= incumbent["loss"]
        )
    ):
        status, reason = "NOT_IMPROVED", "incumbent_not_beaten"
    return {
        "method": "linear",
        "target": target,
        "metric": "f1",
        "baseline_name": "diagnostic_signal",
        "baseline": base,
        "candidate": candidate,
        "incumbent": incumbent,
        "samples": len(rows),
        "groups": len(rows),
        "status": status,
        "reason": reason,
        "elapsed_ms": (time.perf_counter_ns() - start) / 1e6,
    }


def catalog_digest(config, identifiers):
    require(
        type(config) is str
        and re.fullmatch(r"[a-f0-9]{64}", config)
        and 1 <= len(identifiers) <= 64
        and all(
            type(k) is str and re.fullmatch(r"[a-f0-9]{64}", k) for k in identifiers
        )
        and len(set(identifiers)) == len(identifiers),
        "invalid issue catalog",
    )
    return reg.sha(reg.encode([config, sorted(identifiers)]))


def match_issues(contract, value, weights):
    """Compare one incident with a pinned inventory, without sending log text."""
    require(
        contract.target == "diag_known_issue"
        and type(value) is dict
        and set(value) == {"benchmark", "origin", "flags", "ratios", "config", "issues"}
        and type(value["issues"]) is dict
        and type(value["flags"]) is dict
        and type(value["ratios"]) is dict
        and not ({"exact_signature", "same_component"} & value["flags"].keys())
        and "signature_overlap" not in value["ratios"]
        and contract.configuration_sha256
        == catalog_digest(value["config"], value["issues"]),
        "wrong issue catalog",
    )
    scores = []
    for digest, signals in value["issues"].items():
        require(type(signals) is list and len(signals) == 3, "invalid issue signals")
        exact, same, similarity = signals
        row = observe(
            contract,
            {
                "benchmark": value["benchmark"],
                "origin": value["origin"],
                "flags": value["flags"]
                | {"exact_signature": exact, "same_component": same},
                "ratios": value["ratios"] | {"signature_overlap": similarity},
            },
        )
        require(len(weights) == len(row) + 1, "wrong issue model")
        scores.append((lab_cpu.prob(weights, row), digest, exact))
    scores.sort(key=lambda t: (-t[0], t[1]))
    positive = sum(p >= 0.5 for p, _, _ in scores)
    return {
        "status": "UNMATCHED"
        if not positive
        else "POSSIBLE_MATCH"
        if positive == 1
        else "AMBIGUOUS",
        "match": scores[0][1] if positive == 1 else None,
        "evaluated": len(scores),
        "positives": positive,
        "top": [
            {"issue_sha256": key, "score": p, "rule": exact}
            for p, key, exact in scores[:5]
        ],
    }


def stamp():
    return reg.sha(
        reg.encode(
            [
                lab_pilots.MIN_GROUPS,
                FEATURES,
                TARGETS,
                *lab_pilots.scoring_sources(
                    (
                        lab_pilots.holdout,
                        lab_pilots.validate,
                        lab_cpu.prob,
                        lab_cpu.score,
                        validate,
                        observe,
                        rule,
                        metrics,
                        compare,
                        catalog_digest,
                        match_issues,
                    )
                ),
            ]
        )
    )


if __name__ == "__main__":
    print(
        json.dumps({"schema": SCHEMA, "features_sha256": FEATURES, "targets": TARGETS})
    )

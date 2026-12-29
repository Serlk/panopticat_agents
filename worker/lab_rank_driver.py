"""Shared pure scoring rules and a fixed, standard-library-only sandbox driver."""

import hashlib
import json
import math
import sys
from statistics import mean
from types import SimpleNamespace

METRIC_NAMES = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")


def ranking_metrics(
    relevance: dict[str, float], ranked: list[str], k: int
) -> dict[str, float]:
    """Precision, recall, reciprocal rank and graded nDCG at the same cutoff."""
    if type(k) is not int or k < 1:
        raise ValueError("cutoff must be a positive integer")
    if not all(
        type(v) in (int, float) and 0 <= v <= 5 and math.isfinite(v)
        for v in relevance.values()
    ):
        raise ValueError("grades must be finite numbers from 0 to 5")
    relevant = [grade for grade in relevance.values() if grade > 0]
    if not relevant:
        raise ValueError("at least one relevant item is required")
    seen = set()
    true_positive, discount_sum, reciprocal_rank = 0, 0.0, 0.0
    for rank, item in enumerate(ranked[:k], 1):
        grade = 0 if item in seen else relevance.get(item, 0)
        seen.add(item)
        if grade > 0:
            true_positive += 1
            discount_sum += math.expm1(grade * math.log(2)) / math.log2(rank + 1)
            if not reciprocal_rank:
                reciprocal_rank = 1 / rank
    ideal = sum(
        math.expm1(grade * math.log(2)) / math.log2(rank + 1)
        for rank, grade in enumerate(sorted(relevant, reverse=True)[:k], 1)
    )
    return {
        "precision_at_k": true_positive / k,
        "recall_at_k": true_positive / len(relevant),
        "mrr": reciprocal_rank,
        "ndcg_at_k": min(1.0, discount_sum / ideal),
    }


def average_precision(relevance, ids, k):
    unique = set()
    total = 0.0
    for rank, item in enumerate(ids[:k], 1):
        if relevance.get(item, 0) > 0 and item not in unique:
            unique.add(item)
            total += len(unique) / rank
    return total / max(1, min(k, sum(v > 0 for v in relevance.values())))


def distribution(values):
    if not values:
        return {"samples": 0, "mean": None, "p50": None, "p95": None}
    ordered = sorted(values)
    return {
        "samples": len(values),
        "mean": mean(values),
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1],
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def compare_rankings(cases, baseline, candidate, k: int):
    """Score paired lists without mixing source attestations and timing metadata."""
    strategies = {"baseline": baseline, "candidate": candidate}
    report = {}
    pairs = {key: [] for key in METRIC_NAMES}
    resource_fields = ("latency_ms", "context_bytes", "cpu_ms", "gpu_ms", "npu_ms")
    for section in ("baseline", "candidate"):
        scores = []
        resources = {name: [] for name in resource_fields}
        duplicated = unjudged = returned = 0
        for case in cases:
            run = getattr(case, section)
            ids = run.ids[:k]
            scores.append(ranking_metrics(case.relevance, ids, k))
            duplicated += len(ids) - len(set(ids))
            unjudged += sum(item not in case.relevance for item in ids)
            returned += len(ids)
            for name in resource_fields:
                value = getattr(run, name)
                if value is not None:
                    resources[name].append(value)
        report[section] = {
            "strategy": strategies[section].model_dump()
            if strategies[section] is not None
            else None,
            "map_at_k": mean(
                average_precision(c.relevance, getattr(c, section).ids, k)
                for c in cases
            ),
            "scores": {
                name: mean(score[name] for score in scores) for name in METRIC_NAMES
            },
            "measurements": {
                name: distribution(values) for name, values in resources.items()
            },
            "duplicate_positions": duplicated,
            "judged_positions": returned - unjudged,
            "returned_positions": returned,
        }
        for index, score in enumerate(scores):
            for name, value in score.items():
                if section == "baseline":
                    pairs[name].append(value)
                else:
                    pairs[name][index] = value - pairs[name][index]

    return {
        **report,
        "paired_measurement_delta": {
            name: distribution(
                [
                    getattr(case.candidate, name) - getattr(case.baseline, name)
                    for case in cases
                    if getattr(case.candidate, name) is not None
                    and getattr(case.baseline, name) is not None
                ]
            )
            for name in resource_fields
        },
        "paired_delta": {
            name: {
                "mean": mean(values),
                "win": sum(value > 1e-12 for value in values),
                "loss": sum(value < -1e-12 for value in values),
                "tie": sum(abs(value) <= 1e-12 for value in values),
            }
            for name, values in pairs.items()
        },
    }


def side(ids):
    return SimpleNamespace(
        ids=ids,
        latency_ms=None,
        context_bytes=None,
        cpu_ms=None,
        gpu_ms=None,
        npu_ms=None,
    )


def compute(raw):
    req = json.loads(raw)
    if (
        req["api"] != 1
        or not 1 <= len(req["cases"]) <= 2000
        or not 1 <= len(req["cutoffs"]) <= 3
    ):
        raise ValueError("invalid input")
    cases = []
    for grades, left, right in req["cases"]:
        if max(len(grades), len(left), len(right)) > 200:
            raise ValueError("ranking too long")
        cases.append(
            SimpleNamespace(
                relevance=dict(enumerate(grades)),
                baseline=side(left),
                candidate=side(right),
            )
        )
    results = []
    for k in req["cutoffs"]:
        if type(k) is not int or not 1 <= k <= 200:
            raise ValueError("invalid cutoff")
        report = compare_rankings(cases, None, None, k)
        item = {"k": k, "paired_delta": report["paired_delta"]}
        for key in ("baseline", "candidate"):
            item[key] = {
                field: report[key][field]
                for field in (
                    "scores",
                    "map_at_k",
                    "duplicate_positions",
                    "judged_positions",
                    "returned_positions",
                )
            }
        results.append(item)
    return {
        "api": 1,
        "request": hashlib.sha256(raw).hexdigest(),
        "cases": len(cases),
        "results": results,
    }


if __name__ == "__main__":
    try:
        data = sys.stdin.buffer.read(2097153)
        if len(data) > 2097152:
            raise ValueError("oversized request")
        print(json.dumps(compute(data), separators=(",", ":"), allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        RecursionError,
        ZeroDivisionError,
    ):
        raise SystemExit(2) from None

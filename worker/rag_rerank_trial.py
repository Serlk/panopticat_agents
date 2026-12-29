"""Preregistered Pilot B. Pure aggregate checks, no retrieval or model promotion."""

from . import lab_metrics
from .policy import require

ARM = "rerank"
VERSION = "launcher-paired-v1"


def conditions():
    # Exploratory review thresholds, not a significance test or production SLA.
    return {
        "version": VERSION,
        "minimum_positives": 5,
        "minimum_controls": 1,
        "minimum_competitive": 2,
        "minimum_wins": 2,
        "minimum_ndcg_gain": 0.05,
        "coverage": "all_known_relevant_in_pool",
        "max_lost_refs": 0,
        "max_metric_losses": 0,
        "max_overhead_p95_ms": 100,
    }


def coverage(cases, k):
    competitive = complete = lost = recovered = ap_losses = 0
    for case in cases:
        before, after = case.baseline.ids, case.candidate.ids
        require(sorted(before) == sorted(after), "changed candidate pool")
        relevant = {path for path, grade in case.relevance.items() if grade > 0}
        pool = set(before)
        competitive += len(pool) > 1 and bool(pool & relevant)
        complete += relevant <= pool
        a, b = relevant.intersection(before[:k]), relevant.intersection(after[:k])
        lost += len(a - b)
        recovered += len(b - a)
        ap_losses += lab_metrics.average_precision(case.relevance, before, k) > (
            lab_metrics.average_precision(case.relevance, after, k) + 1e-12
        )
    return {
        "competitive": competitive,
        "complete": complete,
        "lost_refs": lost,
        "recovered_refs": recovered,
        "ap_losses": ap_losses,
    }


def decision(report):
    rules = conditions()
    positives = report["positives"]
    count = report["cases"]
    extra = report["overhead_ms"]
    require(
        positives >= rules["minimum_positives"]
        and report["controls"] >= rules["minimum_controls"]
        and positives + report["controls"] == count
        and report["search_ms"]["samples"] == count
        and extra["samples"]
        == report["prediction_ms"]["samples"]
        == report["prediction_thread_cpu_ms"]["samples"]
        == count - report["empty"],
        "incomplete measurement",
    )
    obs = report["coverage"]
    delta = report["delta"]
    gain = delta["ndcg_at_k"]
    # Reordering cannot remove a false positive on a negative control.
    # Keep that diagnostic separate from quality changes on answerable cases.
    checks = {
        "coverage": obs["complete"] == positives
        and not (report["limited"] or report["capped"]),
        "competition": obs["competitive"] >= rules["minimum_competitive"],
        "gain": gain["mean"] >= rules["minimum_ndcg_gain"]
        and gain["win"] >= rules["minimum_wins"],
        "retention": obs["lost_refs"] <= rules["max_lost_refs"],
        "regressions": obs["ap_losses"] + sum(d["loss"] for d in delta.values())
        <= rules["max_metric_losses"],
        "cost": extra["samples"] > 0
        and 0 <= extra["p95"] <= rules["max_overhead_p95_ms"],
    }
    return {
        "checks": checks,
        "verdict": "REVIEW_REQUIRED" if all(checks.values()) else "NOT_MET",
    }

"""Offline context selection on owner-labelled, indivisible source units."""

import inspect
import time
from collections import Counter

from . import lab_cpu, lab_pilots
from . import lab_registry as reg
from .policy import require

TARGET = "context_extract"
KINDS = ("fact", "reference", "identifier", "constraint")


def validate(rows):
    for _, _, x, y in rows:
        require(
            len(x) >= 6
            and set(x[:4]) <= {0, 1}
            and sum(x[:4]) == 1
            and 0.001 <= x[4] <= 65.536
            and x[4] == round(x[4], 3)
            and (not x[3] or y == 1),
            "invalid context unit",
        )


def stamp():
    return reg.sha(
        reg.encode(
            [
                lab_pilots.stamp(),
                KINDS,
                *(inspect.getsource(fn) for fn in (validate, select, compare)),
            ]
        )
    )


def select(x, weights):
    # The decision concerns an entire, immutable unit. Labels are unavailable here.
    return bool(x[3]) or lab_cpu.prob(weights, x) >= 0.5


def compare(rows, weights):
    start = time.perf_counter_ns()
    validate(rows)
    groups = set()
    support = {k: set() for k in KINDS}
    positives = Counter()
    retained = Counter()
    lost = set()
    total = used = 0
    for _, group, x, y in rows:
        groups.add(group)
        size = round(x[4] * 1000)
        total += size
        keep = select(x, weights)
        if keep:
            used += size
        if y:
            kind = KINDS[x[:4].index(1)]
            support[kind].add(group)
            positives[kind] += 1
            if keep:
                retained[kind] += 1
            else:
                lost.add(group)

    def metrics(size, missing, counts):
        return {
            "context_bytes": size,
            "incomplete_groups": missing,
            **{k + "_recall": counts[k] / n for k, n in positives.items()},
        }

    if lost:
        status, reason = "NOT_IMPROVED", "evidence_lost"
    elif min(map(len, support.values())) < lab_pilots.MIN_GROUPS or not any(
        not r[-1] for r in rows
    ):
        status, reason = "INCONCLUSIVE", "insufficient_coverage"
    elif used >= total:
        status, reason = "NOT_IMPROVED", "no_reduction"
    else:
        status, reason = "PASSED", "offline_only"
    return {
        "method": "linear",
        "target": TARGET,
        "metric": "context_bytes",
        "baseline_name": "all_units",
        "baseline": metrics(total, 0, positives),
        "candidate": metrics(used, len(lost), retained),
        "incumbent": None,
        "samples": len(rows),
        "groups": len(groups),
        "status": status,
        "reason": reason,
        "elapsed_ms": (time.perf_counter_ns() - start) / 1e6,
    }

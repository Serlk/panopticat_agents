"""One optional, paired packing experiment. Only counters leave the read transaction."""

import time
from collections import Counter

from . import briefing, memory
from . import lab_metrics as metrics
from .policy import require

METHOD = "atlas-budget-v1"


def scores(labels, entries, k):
    paths = [entry["path"] for entry in entries]
    return metrics.ranking_metrics(labels, paths, k) | {
        "ap": metrics.average_precision(labels, paths, k)
    }


def relevant_refs(labels, entries):
    # A cheaper reference on the same path does not prove equal symbol coverage.
    return Counter(
        briefing.encode(row) for row in entries if labels.get(row["path"], 0) > 0
    )


class Replay:
    def __init__(self, budget, k):
        self.budget = budget
        self.k = k
        self.pack_ms = []
        self.totals = {
            "baseline_bytes": 0,
            "candidate_bytes": 0,
            "control_before": 0,
            "control_after": 0,
            "smaller": 0,
            "same": 0,
            "larger": 0,
            "changed": 0,
            "lost_paths": 0,
            "gained_paths": 0,
            "lost_refs": 0,
            "worse_queries": 0,
            "new_false_hits": 0,
            "remaining_false_hits": 0,
            "incomplete": 0,
            "controls": 0,
        }

    def measure(self, case, hits, baseline):
        start = time.perf_counter_ns()
        entries = briefing.pack(hits, self.k, self.budget)
        after = len(briefing.encode(entries).encode())
        self.pack_ms.append((time.perf_counter_ns() - start) / 1e6)
        require(after <= self.budget, "invalid replay size")
        before = len(briefing.encode(baseline).encode())
        s = self.totals
        s["baseline_bytes"] += before
        s["candidate_bytes"] += after
        s["smaller" if after < before else "larger" if after > before else "same"] += 1
        s["changed"] += int(entries != baseline)
        if case.no_answer:
            s["controls"] += 1
            s["control_before"] += before
            s["control_after"] += after
            s["new_false_hits"] += int(bool(entries) and not baseline)
            s["remaining_false_hits"] += int(bool(entries))
        else:
            labels = case.relevance
            positive = {path for path, grade in labels.items() if grade > 0}
            old = positive.intersection(row["path"] for row in baseline)
            new = positive.intersection(row["path"] for row in entries)
            s["incomplete"] += int(new != positive)
            s["lost_paths"] += len(old - new)
            s["gained_paths"] += len(new - old)
            s["lost_refs"] += (
                relevant_refs(labels, baseline) - relevant_refs(labels, entries)
            ).total()
            a = scores(labels, baseline, self.k)
            b = scores(labels, entries, self.k)
            # Match paired_delta.loss in the pinned lab_rank_driver.
            s["worse_queries"] += int(any(b[m] - a[m] < -1e-12 for m in a))
        return metrics.Ranking(
            ids=[memory.sha(row["path"])[:48] for row in entries], context_bytes=after
        )

    def report(self):
        s = self.totals
        delta = s["baseline_bytes"] - s["candidate_bytes"]
        if s["lost_refs"] or s["new_false_hits"] or s["worse_queries"] or s["larger"]:
            outcome = "REGRESSION"
        elif not s["controls"] or s["incomplete"] or s["remaining_false_hits"]:
            outcome = "INCONCLUSIVE"
        elif delta <= s["control_before"] - s["control_after"]:
            outcome = "NO_POSITIVE_SAVING"
        else:
            outcome = "REVIEW_SAMPLE"
        return dict(
            s,
            method=METHOD,
            limit=self.budget,
            outcome=outcome,
            bytes_saved=delta,
            pack_ms=metrics.distribution(self.pack_ms),
        )

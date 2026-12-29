"""Private, observational skill counters. No scheduling or activation decisions."""

import json
import time
from collections import Counter
from pathlib import Path

from . import context, lab_lifecycle, lab_metrics, retained_analysis, trees
from . import experience as ex
from .git_center import identify
from .lab_replay import SKILL_ID
from .policy import SENSITIVE_PATTERN

MAX_ROWS = 128
MAX_REVIEWS = 128


def stamp(t, number, phase, selected):
    a = t["attempts"][number - 1]
    return trees.digest(
        [
            "skills-v1",
            t["project"],
            t.get("repository_id"),
            t.get("history_binding"),
            t.get("history_policy"),
            t["task_id"],
            number,
            a["provider"],
            a["at"],
            a.get("assigned_base"),
            a.get("profile_version"),
            phase,
            selected,
        ]
    )


def begin(t, selected):
    phase = t["phase"]
    t["attempts"][-1]["skills_v1"] = {
        "phase": phase,
        "stamp": stamp(t, len(t["attempts"]), phase, selected),
    }


def shadow(snapshot, live, result):
    # The worker is the sole publisher. A late shadow result can be lost, but
    # must never update a finished job, a different attempt or the prompt.
    if not (
        live["status"] == "RUNNING"
        and live["task_id"] == snapshot["task_id"]
        and live["owner"] == snapshot["owner"]
        and len(live["attempts"]) == len(snapshot["attempts"])
        and live["attempts"]
        and live["attempts"][-1]["at"] == snapshot["attempts"][-1]["at"]
    ):
        return
    receipt = live["attempts"][-1].get("skills_v1")
    if receipt and receipt == snapshot["attempts"][-1].get("skills_v1"):
        receipt["suggestions"] = len(result["recommendations"])


def observed(t, number, a):
    """Old inspections attest names only. Never reconstruct a historical version."""
    profile = t.get("profile") or {}
    version = a.get("profile_version")
    provider = a["provider"]
    if not (
        provider in ("codex", "kimi")
        and type(version) is int
        and version >= 0
        and version == profile.get("version")
        and ex.revision(a.get("assigned_base"))
        and ex.recorded_at(a.get("at"))
    ):
        return None
    selected = context.selection(profile, provider)
    if not isinstance(selected, dict) or not all(
        ex.matching(name, SKILL_ID)
        and not SENSITIVE_PATTERN.search(name.encode())
        and ex.digest(value)
        for name, value in selected.items()
    ):
        return None
    receipt = a.get("skills_v1", {})
    inspection = a.get("inspection", {})
    if not isinstance(receipt, dict) or not isinstance(inspection, dict):
        return None
    if "skills_v1" in a:
        if receipt.get("stamp") != stamp(t, number, receipt.get("phase"), selected):
            return None
    elif not inspection:
        return None
    prepared, reads = set(), set()
    if inspection:
        if inspection.get("selected") != list(selected):
            # The JSON store can sort object keys independently of list order.
            names = inspection.get("selected")
            if (
                not isinstance(names, list)
                or not all(isinstance(s, str) for s in names)
                or sorted(names) != sorted(selected)
            ):
                return None
        static = inspection.get("static_read")
        if type(static) is not bool or static != bool(t.get("static_read")):
            return None
        if static:
            recorded = inspection.get("skills_read")
            if not isinstance(recorded, list) or not all(
                isinstance(s, str) and s in selected for s in recorded
            ):
                return None
            reads.update(recorded)
        elif (
            provider == "codex"
            and inspection.get("prompt_skills") == inspection["selected"]
        ):
            prepared.update(selected)
    if (
        provider == "kimi"
        and not t.get("static_read")
        and receipt.get("copies") == trees.digest(selected)
    ):
        prepared.update(selected)
    return selected, prepared, reads, receipt


class Ledger:
    """One pass with the existing cohort reader, bounded joins and response."""

    def __init__(self, e, pid, *, pin=None):
        self.e, self.pid = e, pid
        self.pin = pin or retained_analysis.grant(e, pid)
        self.repo = identify(Path(self.pin[0]) / ".git") if self.pin else None
        self.before = time.time()
        self.rows = {}
        self.totals = Counter()
        self.lookups = 0

    def allowed(self, t):
        return (
            t.get("project") == self.pid
            and t.get("repository_id") == self.repo
            and retained_analysis.matches(t, self.pin)
        )

    def outcome(self, t, a):
        if not (
            a.get("failed") is False
            and a.get("assigned_base") == t.get("base_revision")
            and t.get("phase") == t["kind"]
            and not t.get("rollback")
            and ex.digest(t.get("result_revision"))
        ):
            return None
        if t["kind"] == "task":
            if (
                t.get("authors") == [a["provider"]]
                and lab_metrics.verified_integration(t)
                and ex.review_proven(t, ex.test_evidence(t, self.before), self.before)
                and a["end"] <= t["decision"]["test_at"]
            ):
                return "integrated"
            return None
        if t["kind"] not in ("analyze", "research") or a["provider"] == "codex":
            return None
        if t.get("assessment_by_v1") != "codex_rating" or not t.get("assessment_v1"):
            return None
        key = (t.get("codex_rating") or {}).get("task")
        if not ex.matching(key, ex.TASK_ID):
            return None
        if self.lookups >= MAX_REVIEWS:
            self.totals["limited"] += 1
            return None
        self.lookups += 1
        row = self.e.db.execute(
            "SELECT body FROM jobs WHERE project=? AND id=?", (self.pid, key)
        ).fetchone()
        if not row:
            return None
        review = json.loads(row[0])
        if not (self.allowed(review) and review.get("task_id") == key):
            return None
        proof = retained_analysis.historical(t, [review], self.pin)
        if not proof or not a["end"] <= proof[1] <= self.before:
            return None
        if not (t.get("cleaned") or review.get("cleaned")):
            live = ex.analysis_record(t, {key: review}, self.before)
            if not live or live[0] != "ANALYSIS_RATED":
                return None
        return "positive" if proof[0] else "issues"

    def capture(self, t, attempts, *, select=None):
        if (
            not self.allowed(t)
            or t.get("advisory")
            or t.get("order_digest")
            or t.get("triage")
        ):
            return
        if len(attempts) != len(t.get("attempts") or ()):
            return
        single = (
            len(attempts) == 1
            and lab_lifecycle.ledger_intact(t, attempts)
            and not t.get("iterations")
        )
        for number, a in enumerate(attempts, 1):
            if a["provider"] not in ("codex", "kimi"):
                continue
            if select is not None and not select.eligible(t, a):
                continue
            self.totals["attempts"] += 1
            evidence = observed(t, number, a)
            if evidence is None:
                self.totals["unknown"] += 1
                continue
            selected, prepared, reads, receipt = evidence
            if select is not None:
                if not receipt:
                    self.totals["unknown"] += 1
                    continue
                selected = select.subset(selected)
                prepared.intersection_update(selected)
                reads.intersection_update(selected)
            count = receipt.get("suggestions")
            if type(count) is int and 0 <= count <= 2:
                self.totals["shadow"] += 1
                self.totals["suggestions"] += count
            if not selected:
                continue
            self.totals["assigned"] += 1
            self.totals["prepared"] += bool(prepared)
            self.totals["read"] += bool(reads)
            outcome = None
            if single and receipt.get("phase") == t["kind"] and (prepared or reads):
                outcome = self.outcome(t, a)
                if outcome:
                    self.totals[outcome] += 1
            if len(attempts) > 1:
                self.totals["multiple"] += 1
            for name, digest in sorted(selected.items()):
                key = (a["provider"], name, digest if receipt else None)
                if key not in self.rows and len(self.rows) >= MAX_ROWS:
                    self.totals["omitted"] += 1
                    continue
                row = self.rows.setdefault(key, Counter())
                row["assigned"] += 1
                row["prepared"] += name in prepared
                row["read"] += name in reads
                if outcome and (name in prepared or name in reads):
                    row[outcome] += 1

    def result(self):
        if not self.pin or retained_analysis.grant(self.e, self.pid) != self.pin:
            return None
        fields = ("assigned", "prepared", "read", "integrated", "positive", "issues")
        # Version labels stay distinct even if two stored digests share a prefix.
        prefixes = Counter(value[:12] for value in {k[2] for k in self.rows} if value)

        def label(value):
            if not value:
                return None
            return value if prefixes[value[:12]] > 1 else value[:12]

        return {
            "review_checks": self.lookups,
            **{
                k: self.totals[k]
                for k in (
                    *fields,
                    "attempts",
                    "unknown",
                    "shadow",
                    "suggestions",
                    "multiple",
                    "limited",
                    "omitted",
                )
            },
            "rows": [
                {
                    "provider": key[0],
                    "name": key[1],
                    "version": label(key[2]),
                    **{k: row[k] for k in fields},
                }
                for key, row in sorted(
                    self.rows.items(),
                    key=lambda item: (
                        -item[1]["read"],
                        -item[1]["assigned"],
                        *item[0][:2],
                        item[0][2] or "",
                    ),
                )
            ],
        }

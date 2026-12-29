"""Owner-only comparison of private description trials with observed worker versions."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass

from . import (
    context,
    lab_metrics,
    lab_periods,
    lab_release,
    memory,
    monitor_history,
    rag_reports,
    retained_analysis,
    skill_evidence,
    skill_shadow,
)
from . import lab_registry as reg
from . import skill_trial as trial
from .policy import require
from .skill_graph import Entry
from .store import Store

METHOD = "skill-observations-v1"
ARMS = ("lexical", "description")


def version_tagger(e, ns, agent, category):
    tag = trial.tagger(e, ns, METHOD)
    return lambda name, digest: tag([agent, category, name, digest])


def prepare(e, ns, s, index, preview, profile, version):
    """No label, raw skill digest or text in the evaluation registry."""
    name = s.candidate.name
    version_tag = version_tagger(e, ns, s.agent, s.category)
    return {
        "protocol": METHOD,
        "profile_version": version,
        "preview_catalog": trial.selection(profile, preview, s.category, s.agent)[1],
        "versions": {
            arm: version_tag(name, catalog.entries[name].digest)
            for arm, catalog in zip(ARMS, (index, preview), strict=True)
        },
    }


@dataclass(frozen=True)
class Match:
    ns: str
    receipt: str
    report: str
    agent: str
    category: str
    revision: str
    profile_version: int
    name: str
    original: str
    candidate: str
    current: str

    def eligible(self, t, a):
        return (
            a["provider"] == self.agent
            and t.get("category")
            == (t.get("profile") or {}).get("category")
            == self.category
            # Refresh can move the task to a newer base. The original observation
            # stays on the assigned base. Ledger.outcome checks both revisions.
            and a.get("assigned_base") == self.revision
            and a.get("profile_version") == self.profile_version
        )


@dataclass(frozen=True, repr=False)
class Evidence:
    """Single synchronous decision only. Never persist or send to an executor."""

    grant: tuple
    match: Match
    plan: dict
    metrics: dict
    proposal: dict
    raw: bytes
    entry: Entry


def resolve(e, pid, receipt):
    checked = evidence(e, pid, receipt)
    return checked.grant, checked.match


def evidence(e, pid, receipt):
    """Verify both immutable trials and the current allowed project catalog."""
    ns, policy = rag_reports.binding(e, pid)
    pin = retained_analysis.grant(e, pid)
    require(pin, "grant required")
    plan, obj, result = skill_shadow.recorded(e, ns, receipt)
    link = plan.get("observations") or {}
    shadow = plan.get("shadow") or {}
    metrics = result["metrics"]
    agent, category = plan["agent"], plan["category"]
    version = link.get("profile_version")
    require(
        link.get("protocol") == METHOD
        and shadow.get("protocol") == skill_shadow.METHOD
        and not plan["npu"]
        and plan["policy"] == policy
        and metrics.get("finding") == skill_shadow.decision(metrics["arms"]),
        "ineligible comparison",
    )
    parent, base, original = skill_shadow.recorded(e, ns, shadow["source"])
    require(
        not parent.get("shadow")
        and base["result"] == shadow["report"]
        and all(
            parent[k] == plan[k]
            for k in (
                "agent",
                "category",
                "revision",
                "catalog",
                "policy",
                "methodology",
                "k",
            )
        )
        and set(parent["holdouts"]).isdisjoint(plan["holdouts"])
        and original["metrics"].get("proposal")
        and original["metrics"]["proposal"]
        == skill_shadow.proposal(original["metrics"]["arms"]),
        "invalid source",
    )
    current_pin, profile, _, _ = memory.scope(e, pid, False)
    index = context.catalog(e, profile)
    fixed, catalog, _ = trial.selection(profile, index, category, agent)
    versions = link["versions"]
    current = "lexical" if catalog == plan["catalog"] else "description"
    require(
        type(version) is int
        and version == current_pin[0]
        and catalog in (plan["catalog"], link["preview_catalog"])
        and versions["lexical"] != versions["description"],
        "catalog changed",
    )
    version_tag = version_tagger(e, ns, agent, category)
    matches = [
        name
        for name, entry in index.entries.items()
        if index.available(name, agent)
        and name not in fixed.hashes
        and version_tag(name, entry.digest) == versions[current]
    ]
    require(len(matches) == 1, "version unavailable")
    name = matches[0]
    raw, entry = skill_shadow.local_file(e, pid, name, index.entries[name])
    match = Match(
        ns,
        receipt,
        obj["result"],
        agent,
        category,
        plan["revision"],
        version,
        name,
        versions["lexical"],
        versions["description"],
        current,
    )
    return Evidence(
        pin, match, plan, metrics, original["metrics"]["proposal"], raw, entry
    )


class Filter:
    def __init__(self, reader, match):
        self.tag = version_tagger(reader, match.ns, match.agent, match.category)
        self.match = match
        self.eligible = match.eligible
        self.labels = {}

    def subset(self, selected):
        m = self.match
        digest = selected.get(m.name)
        if digest:
            if digest in self.labels:
                return {m.name: digest}
            value = self.tag(m.name, digest)
            for arm, fingerprint in zip(ARMS, (m.original, m.candidate), strict=True):
                if value == fingerprint:
                    self.labels[digest] = arm
                    return {m.name: digest}
        return {}


def read(cfg, pid, pin, match):
    reader = Store(cfg, read_only=True)
    with closing(reader.db), lab_release.snapshot(reader):
        reader.db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, lab_periods.MAX_BYTES)
        require(reg.scope(reader, pid) == match.ns, "changed repository")
        ledger = skill_evidence.Ledger(reader, pid, pin=pin)
        select = Filter(reader, match)
        remaining = lab_periods.MAX_BYTES
        cursor = reader.db.execute(
            """SELECT id,body FROM jobs WHERE project=? AND id IS NOT NULL
            ORDER BY id LIMIT ?""",
            (pid, lab_periods.MAX_JOBS + 1),
        )
        for i, (ident, body) in enumerate(cursor):
            remaining -= len(body.encode())
            if i >= lab_periods.MAX_JOBS or remaining < 0:
                return {"status": "OVER_LIMIT"}
            t = json.loads(body)
            if t.get("task_id") == ident and t.get("kind") in lab_metrics.WORK_KINDS:
                ledger.capture(t, lab_metrics.valid_attempts(t), select=select)
        reader.assert_current()
        require(not ledger.totals["omitted"], "incomplete version scan")
        fields = ("assigned", "prepared", "read", "integrated", "positive", "issues")
        counts = {arm: dict.fromkeys(fields, 0) for arm in ARMS}
        for (_, _, digest), row in ledger.rows.items():
            counts[select.labels[digest]] = {k: row[k] for k in fields}
        return {
            "status": "OBSERVED",
            "at": ledger.before,
            "catalog": match.current,
            "eligible": ledger.totals["attempts"],
            "unknown": ledger.totals["unknown"],
            "review_checks": ledger.lookups,
            "limited": ledger.totals["limited"],
            "arms": counts,
        }


async def report(e, pid, receipt, authorize):
    def validate():
        authorize()
        e.assert_current()
        return resolve(e, pid, receipt)

    pin, match = validate()
    try:
        result = await monitor_history.offload(read, e.cfg, pid, pin, match)
    except sqlite3.DataError as exc:
        if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_TOOBIG:
            raise
        result = {"status": "OVER_LIMIT"}
    if result["status"] == "OBSERVED":
        from . import skill_release, skill_review

        result["review"] = await skill_review.projection(e, pid, match)
        release = await skill_release.observation(e, pid, match)
        if release:
            result["release"] = release
    require(validate() == (pin, match), "comparison changed")
    return {"project": pid, "receipt": receipt, "observations": result}

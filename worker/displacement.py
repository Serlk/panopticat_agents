"""Descriptive Codex worker comparison. No provider calls, routing or quality writes."""

from collections import defaultdict
from dataclasses import dataclass, field

from . import (
    attempt_environment,
    lab_lifecycle,
    lab_metrics,
    retained_analysis,
    supervision,
    trees,
    usage,
)
from .git_safe import HASH

CLOSED = {"COMPLETED", "APPLIED", "FAILED", "CANCELLED", "REJECTED"}
REVIEW_CLOSED = CLOSED - {"APPLIED"}
GAPS = (
    "history",
    "scope",
    "model",
    "environment",
    "usage",
    "outcome",
    "small",
    "retention",
    "retry",
)


def counters(pid):
    return dict.fromkeys(
        (
            "delegated",
            "matched",
            "baseline",
            "actual",
            "reviews",
            "measured_reviews",
            "review_tokens",
            "fallbacks",
            "measured_fallbacks",
            "fallback_tokens",
            "closed",
            "covered",
            "observed",
            "control_closed",
            "control_covered",
            "control_observed",
            "unknown_codex",
            "requested_codex",
            "direct_closed",
            "direct_accepted",
            "accepted",
            "groups",
        ),
        0,
    ) | {"project_id": pid, "method": 2, "gaps": dict.fromkeys(GAPS, 0)}


@dataclass
class Arm:
    closed: int = 0
    accepted: int = 0
    cost: int = 0


@dataclass
class Cohort:
    direct: Arm = field(default_factory=Arm)
    delegated: Arm = field(default_factory=Arm)
    models: dict = field(default_factory=dict)
    environments: dict = field(default_factory=dict)
    gaps: set = field(default_factory=set)

    def capture(self, t, attempts, cost, complete, judgment):
        first = attempts[0]
        provider = first["provider"]
        arm = self.direct if provider == "codex" else self.delegated
        arm.closed += 1
        arm.accepted += int(judgment is True)
        arm.cost += cost
        if not complete:
            self.gaps.add("usage")
        if judgment is None:
            self.gaps.add("outcome")
        # A Codex control and another provider cannot share a runtime signature.
        # Compare *initial* conditions within provider, preserving all retries.
        env = attempt_environment.key(first)
        if not env or self.environments.setdefault(provider, env) != env:
            self.gaps.add("environment")
        for a in attempts:
            if (
                a.get("assigned_base") != t.get("base_revision")
                or a.get("profile_version") != first.get("profile_version")
                or a.get("rag_assigned") is not first.get("rag_assigned")
            ):
                self.gaps.add("scope")
            self.check_model(a)

    def check_model(self, a):
        pid = a["provider"]
        model = usage.model_name(a.get("assigned_model"))
        # Do not silently pool a pre-dispatch assignment with hook observations.
        requested = usage.requested_model(a)
        key = ("request", requested) if requested else ("assignment", model)
        if (
            key[1] == "UNKNOWN"
            or usage.conflict(a)
            or model != a.get("model", model)
            or self.models.setdefault(pid, key) != key
        ):
            self.gaps.add("model")

    def report(self, row):
        d, x = self.direct, self.delegated
        if not x.closed:
            return
        if min(d.accepted, x.accepted) < lab_lifecycle.MIN_ACCEPTED:
            self.gaps.add("small")
        if self.gaps:
            for gap in self.gaps:
                row["gaps"][gap] += x.closed
            return
        row["groups"] += 1
        row["direct_closed"] += d.closed
        row["direct_accepted"] += d.accepted
        row["matched"] += x.closed
        row["accepted"] += x.accepted
        row["baseline"] += round(d.cost * x.accepted / d.accepted)
        row["actual"] += x.cost


def scope(t):
    """Private join key. Never send paths, task text or digests to the dashboard."""
    # Use immutable tuples in this one read transaction. No serialization or
    # cryptographic digest of every path list on every monitor refresh.
    fields = tuple(
        t.get(k)
        for k in (
            "root",
            "repository_id",
            "branch",
            "history_policy",
            "kind",
            "role",
            "category",
            "complexity",
            "risk",
            "mode",
        )
    )
    if not all(isinstance(v, str) and v for v in fields) or "paths" not in t:
        return None
    lists = []
    for key in (
        "paths",
        "depends_on",
        "required_skills",
        "required_tools",
        "required_capabilities",
    ):
        names = t.get(key, [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            return None
        lists.append(tuple(sorted(names)) if names else ())
    return (
        *fields,
        t.get("history_binding"),
        bool(t.get("static_read")),
        bool(t.get("shared_scope")),
        t.get("scope_policy"),
        trees.pack(t["restrictions"]) if t.get("restrictions") else None,
        *lists,
    )


def archived(t, reviews):
    if t.get("cleaned"):
        return True
    rating = t.get("codex_rating") or {}
    return (
        bool(rating)
        and any(
            r.get("cleaned") and r.get("task_id") == rating.get("task") for r in reviews
        )
        and (
            not t.get("operator_rating")
            or t["operator_rating"].get("stamp") != supervision.stamp(t)
        )
    )


def outcome(t, reviews, *, pin=None):
    if t["status"] in {"FAILED", "CANCELLED", "REJECTED"} or t.get("rollback"):
        return False
    if t["kind"] == "task":
        # Multi-author integrations can be accepted without crediting one author.
        return (
            True
            if t.get("phase") == "task" and lab_metrics.verified_integration(t)
            else None
        )
    if archived(t, reviews):
        record = retained_analysis.historical(t, reviews, pin)
        return record[0] if record else None
    decision, _ = lab_metrics.verified_outcome(t, t.get("owner"))
    if decision is not None:
        return decision
    if not supervision.assessable(t):
        return None
    rating = supervision.record(t)
    if type(rating.get("value")) is not int or rating["value"] not in (-1, 1):
        return None
    for review in reviews:
        link = review["advisory"]
        if (
            rating.get("task") == review["task_id"]
            and link.get("analysis") == rating.get("stamp")
            and link.get("digest") == t.get("result_revision")
            and review["status"] == "COMPLETED"
            and review["owner"] == "codex"
            and review.get("role") == "code_reviewer"
            and len(review.get("attempts", ())) == 1
            and review["attempts"][0].get("failed") is False
            and review.get("analysis_verdict") == rating["value"]
        ):
            return rating["value"] == 1
    return None


def measure(t, row):
    """Collect all observed review and takeover costs independently of matching."""
    attempts = lab_metrics.valid_attempts(t)
    complete = lab_lifecycle.ledger_intact(t, attempts)
    external = False
    cost = 0
    review = t.get("advisory") or t.get("role") in {
        "code_reviewer",
        "security_reviewer",
    }
    for a in attempts:
        if a["provider"] != "codex":
            external = True
            continue
        if usage.requested_model(a):
            row["requested_codex"] += 1
        elif usage.model_name(a.get("assigned_model", a.get("model"))) == "UNKNOWN":
            row["unknown_codex"] += 1
        tokens, full = usage.measurement(a)
        complete &= full
        cost += tokens or 0
        purpose = "review" if review else "fallback" if external else None
        if purpose:
            row[purpose + "s"] += 1
            if full:
                row["measured_" + purpose + "s"] += 1
                row[purpose + "_tokens"] += tokens
    return attempts, cost, complete


def chains(parents):
    """Retry is a new ledger row but the same objective. Walk each row at most once."""
    links = {}
    incoming = defaultdict(int)
    for key, (t, *_) in parents.items():
        target = t.get("retry_id")
        if target:
            links[key] = (*key[:2], target)
            incoming[links[key]] += 1
    if not links:
        for record in parents.values():
            yield [record], True
        return
    visited = set()
    # Roots precede any remaining corrupt cycles. Never follow a foreign key.
    for key in [k for k in parents if not incoming[k]] + list(parents):
        if key in visited:
            continue
        chain = []
        while key in parents and key not in visited and incoming[key] < 2:
            visited.add(key)
            chain.append(parents[key])
            if key not in links:
                break
            key = links[key]
        if not chain:
            visited.add(key)
            chain = [parents[key]]
        valid = not chain[-1][0].get("retry_id") and incoming[key] < 2
        yield chain, valid


def comparison(jobs, *, pins=None):
    stats = {}
    parents = {}
    reviews = defaultdict(list)
    for t in jobs:
        pid = t["project"]
        if pid not in stats:
            stats[pid] = counters(pid)
        row = stats[pid]
        attempts, cost, complete = measure(t, row)
        link = t.get("advisory")
        if link:
            reviews[pid, t.get("root"), link.get("source")].append(
                (t, attempts, cost, complete)
            )
            continue
        if (
            t.get("triage")
            or t.get("order_digest")
            or t.get("role") in {"code_reviewer", "security_reviewer"}
        ):
            continue
        if t.get("kind") in (*supervision.READ, "task") and not (
            t.get("local_only")
            or t.get("read_contract")
            or t.get("script_name")
            or t.get("rag_sample")
        ):
            parents[pid, t.get("root"), t["task_id"]] = (t, attempts, cost, complete)

    groups = defaultdict(Cohort)
    uncertain = set()
    for chain, valid in chains(parents):
        t = chain[0][0]
        pid = t["project"]
        row = stats[pid]
        attempts = [a for _, items, _, _ in chain for a in items]
        if not attempts:
            continue
        delegated = attempts[0]["provider"] != "codex"
        row["delegated"] += int(delegated)
        last = chain[-1][0]
        if len(chain) == 1 and last.get("status") not in CLOSED:
            continue
        cost = 0
        complete = True
        linked_attempts = []
        for job, _, amount, intact in chain:
            cost += amount
            complete &= intact
            linked = reviews.get((pid, job.get("root"), job["task_id"]), ())
            # A later operator assessment cannot erase an earlier billed review.
            rating = job.get("codex_rating")
            if rating:
                complete &= any(rating.get("task") == r[0]["task_id"] for r in linked)
            for review, rounds, tokens, recorded in linked:
                link = review["advisory"]
                # Earlier result digests are chargeable, never proof for a new one.
                cost += tokens
                linked_attempts.extend(rounds)
                complete &= (
                    recorded
                    and review["status"] in REVIEW_CLOSED
                    and bool(link.get("digest"))
                    and link.get("branch") == job.get("branch") == review.get("branch")
                    and link.get("base")
                    == job.get("base_revision")
                    == review.get("base_revision")
                    and job.get("repository_id") == review.get("repository_id")
                )
        # Open successors cannot close their predecessor's comparison early.
        if last.get("status") not in CLOSED:
            key = scope(t)
            uncertain.add((pid, key))
            continue
        prefix = "" if delegated else "control_"
        row[prefix + "closed"] += 1
        row[prefix + "covered"] += int(complete and valid)
        row[prefix + "observed"] += cost
        first = attempts[0]
        if attempt_environment.legacy(first):
            row["gaps"]["history"] += int(delegated)
            continue
        key = scope(t)
        if key is None:
            row["gaps"]["scope"] += int(delegated)
            continue
        base = first.get("assigned_base")
        version = first.get("profile_version")
        rag = first.get("rag_assigned")
        if (
            not isinstance(base, str)
            or not HASH.fullmatch(base)
            or type(version) is not int
            or version < 0
            or type(rag) is not bool
        ):
            # A missing initial assignment, including on an expensive failure,
            # leaves all otherwise plausible controls ambiguous.
            uncertain.add((pid, key))
            row["gaps"]["scope"] += int(delegated)
            continue
        group = groups[pid, key, base, version, rag]
        if (
            not valid
            or any(
                job["status"] not in {"FAILED", "CANCELLED"} for job, *_ in chain[:-1]
            )
            or any(
                scope(job) != key or job.get("base_revision") != base
                for job, *_ in chain[1:]
            )
        ):
            group.gaps.add("retry")
        for a in linked_attempts:
            group.check_model(a)
        evidence = [r[0] for r in linked]
        judgment = outcome(
            last,
            evidence,
            pin=pins.get(pid)
            if pins is not None
            and last.get("assessment_v1")
            and archived(last, evidence)
            else None,
        )
        if judgment is None and archived(last, evidence):
            group.gaps.add("retention")
        group.capture(t, attempts, cost, complete, judgment)
    for (pid, key, *_), group in groups.items():
        if (pid, key) in uncertain:
            group.gaps.add("scope")
        group.report(stats[pid])
    return list(stats.values())

"""One project at a time. Closed worker jobs only, with no chat attribution."""

from collections import defaultdict
from typing import NamedTuple

from . import attempt_environment, usage
from .git_safe import HASH


class Spend(NamedTuple):
    provider: str
    model: str
    observed: int | None
    complete: bool
    failed: bool
    runtime: str | None = None


# At most two 1 KiB payloads per claim. Cap before dropping preflight refusals.
MAX_DIAGNOSTICS = 8192


def diagnostic_costs(db, pid):
    by_task = defaultdict(list)
    for _, tid, binding, model, counters, failed, runtime in usage.triage_calls(
        db, pid, limit=MAX_DIAGNOSTICS
    ):
        amount, complete = usage.measurement({"transport_usage": counters})
        by_task[tid].append(
            (binding, Spend("p100", model, amount, complete, failed, runtime))
        )
    return by_task


def diagnostic_evidence(t, ledger):
    """Report a broken join without exposing costs from a different identity."""
    if not ledger or not (entries := ledger.get(t["task_id"])):
        return (), True
    identity = usage.triage_binding(t)
    matched = tuple(
        spend for binding, spend in entries if binding is None or binding == identity
    )
    return matched, len(matched) == len(entries)


def diagnostics_for(t, ledger):
    yield from diagnostic_evidence(t, ledger)[0]


def ledger_intact(t, attempts):
    """RUNNING follows dispatch. Some older histories only retain a suffix."""
    if not attempts or len(attempts) != len(t.get("attempts") or ()):
        return False
    previous_end = 0
    for attempt in attempts:
        start, end = attempt.get("at"), attempt.get("end")
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not (0 < start <= end < 10**12 and start >= previous_end)
        ):
            return False
        previous_end = end
    terminal_unowned = t.get("owner") == "unassigned" and t.get("status") in {
        "FAILED",
        "CANCELLED",
    }
    if t.get("client_edit") or (
        not terminal_unowned and t.get("owner") != attempts[-1]["provider"]
    ):
        return False
    if not set(t.get("authors") or ()) <= {a["provider"] for a in attempts}:
        return False
    running = 0
    for _, state, note in t.get("history") or ():
        if state == "CHANGES_REQUESTED" and note == "Codex takeover":
            return False
        running += state == "RUNNING"
    return running <= len(attempts)


def component(provider, model):
    return dict.fromkeys(
        (
            "attempts",
            "complete",
            "reported",
            "tokens",
            "failed_tokens",
            "review_tokens",
            "reviews",
            "review_reported",
            "failed",
            "failed_reported",
        ),
        0,
    ) | {"provider": provider, "model": model}


def add_component(components, spend, review):
    key = spend.provider, spend.model
    if key not in components:
        components[key] = component(*key)
    row = components[key]
    if spend.provider == "p100":
        row["runtime_reports"] = row.get("runtime_reports", 0) + int(
            spend.runtime is not None
        )
    row["attempts"] += 1
    row["complete"] += int(spend.complete)
    row["reviews"] += int(review)
    row["failed"] += int(spend.failed)
    if spend.observed is not None:
        row["reported"] += 1
        row["tokens"] += spend.observed
        if review:
            row["review_reported"] += 1
            row["review_tokens"] += spend.observed
        if spend.failed:
            row["failed_reported"] += 1
            row["failed_tokens"] += spend.observed


def charge_diagnostic(group, spend):
    add_component(group["components"], spend, False)
    # Only RAG arms hold this private set. Ordinary workflows are serialized.
    if "diagnostic_runtimes" in group:
        group["diagnostic_runtimes"].add(spend.runtime)


def bucket(category, complexity, kind):
    return {
        "category": category,
        "complexity": complexity,
        "kind": kind,
        "closed": 0,
        "accepted": 0,
        "covered": 0,
        "switched": 0,
        "components": {},
    }


MIN_ACCEPTED = 3
MAX_PAIRS = 40


class Assignment(NamedTuple):
    scope: tuple
    enabled: bool
    requested: str | None
    valid: bool
    hinted: bool


class RagPairs:
    """Compare initial policy within one registry root. No reclassification by success."""

    def __init__(self, environments):
        self.groups = {}
        self.environments = environments
        self.uncertain = set()
        self.observed = defaultdict(set)
        self.unassigned = 0
        self.eligible = 0
        self.retries = 0
        self.pending = 0
        self.broken = False
        self.overflow = False

    @staticmethod
    def evidence(t, key, attempts):
        raw = t.get("attempts") or ()
        first = raw[0] if raw and isinstance(raw[0], dict) else {}
        assigned = first.get("rag_assigned")
        if type(assigned) is not bool or not attempts:
            return None
        # The potentially private joining fields never enter the response.
        base = first.get("assigned_base")
        version = first.get("profile_version")
        source = attempts[0]
        policy = (
            t.get("repository_id"),
            t.get("branch"),
            base,
            version,
            t.get("role"),
            t.get("risk"),
            t.get("mode"),
            bool(t.get("static_read")),
            len(t.get("paths") or ()),
        )
        scope = (
            key,
            policy,
            source.provider,
            first.get("assigned_model", source.model),
            attempt_environment.legacy(first),
        )
        # Missing context on a failed delivery must not reduce the price
        # of every plausible environment by silently removing that attempt.
        env = attempt_environment.key(first)
        scope = (*scope, env)
        valid = True
        # Keep the original assignment as the join key. Splitting on a
        # post-dispatch observation would drop failures with no hook evidence.
        requested = usage.request_label(first)
        if (
            base != t.get("base_revision")
            or source.model != (requested or first.get("assigned_model", source.model))
            or not isinstance(base, str)
            or not HASH.fullmatch(base)
            or type(version) is not int
            or version < 0
            or "UNKNOWN" in key
            or len(attempts) != len(raw)
            or any(not t.get(k) for k in ("role", "risk", "mode", "branch"))
        ):
            valid = False
        hinted = False
        for a in raw:
            if not isinstance(a, dict):
                valid = False
                continue
            if (
                usage.conflict(a)
                or a.get("assigned_base") != base
                or a.get("profile_version") != version
                or a.get("rag_assigned") is not assigned
            ):
                valid = False
            info = a.get("rag")
            if info is not None:
                if (
                    not isinstance(info, dict)
                    or info.get("mode")
                    not in (
                        {
                            "NPU",
                            "TEXT",
                            "CACHE",
                            "EMPTY",
                            "UNAVAILABLE",
                            "OFFLINE",
                            "BUSY",
                        }
                        if assigned
                        else {"DISABLED"}
                    )
                    or type(info.get("selected")) is not int
                    or info["selected"] < 0
                    or (not assigned and info["selected"])
                ):
                    valid = False
                elif info["selected"]:
                    hinted = True
        return Assignment(scope, assigned, requested, valid, hinted)

    def assign(self, initial, retries=()):
        if initial is None:
            self.unassigned += 1
            return None
        self.eligible += 1
        scope = initial.scope
        if not scope[-1]:
            self.uncertain.add(scope[:-1])
        if scope not in self.groups:
            self.groups[scope] = [
                bucket(*scope[0])
                | {"with_hints": 0, "valid": True, "diagnostic_runtimes": set()}
                for _ in range(2)
            ]
        arm = self.groups[scope][int(initial.enabled)]
        if initial.requested:
            self.observed[scope].add(initial.requested)
        arm["valid"] &= initial.valid
        hinted = initial.hinted
        for other in retries:
            # Like an in-job handoff, the retry may switch provider. It must
            # never create a new control or silently change the RAG policy.
            if (
                other is None
                or not other.valid
                or not other.scope[-1]
                or other.enabled != initial.enabled
                or other.scope[:2] != scope[:2]
            ):
                arm["valid"] = False
            elif other.hinted:
                hinted = True
        arm["with_hints"] += int(hinted)
        return arm

    def report(self):
        report = {
            "eligible": self.eligible,
            "retries": self.retries,
            "pending_retries": self.pending,
            "retry_history_incomplete": self.broken,
            "retry_limit_exceeded": self.overflow,
            "unassigned": self.unassigned,
            "minimum": MIN_ACCEPTED,
            "insufficient": 0,
            "incomplete": 0,
            "gaps": {
                "unknown_model": 0,
                "environment": 0,
                "missing_usage": 0,
                "unjudged": 0,
                "invalid": 0,
            },
            "omitted": 0,
            "pairs": [],
        }
        for scope, arms in self.groups.items():
            off, on = arms
            runtimes = off["diagnostic_runtimes"] | on["diagnostic_runtimes"]
            gaps = {
                "environment": scope[:-1] in self.uncertain
                or None in runtimes
                or len(runtimes) > 1,
                "unknown_model": len(self.observed.get(scope, ())) > 1
                or any(m == "UNKNOWN" for a in arms for _, m in a["components"]),
                "missing_usage": any(
                    c["complete"] < c["attempts"]
                    for a in arms
                    for c in a["components"].values()
                ),
                "unjudged": any(a.get("unjudged") for a in arms),
                "invalid": self.broken
                or any(not a["valid"] or a["covered"] != a["closed"] for a in arms),
            }
            if any(gaps.values()):
                for key, missing in gaps.items():
                    report["gaps"][key] += int(missing)
                report["incomplete"] += 1
                continue
            if min(a["accepted"] for a in arms) < MIN_ACCEPTED:
                report["insufficient"] += 1
                continue
            if len(report["pairs"]) >= MAX_PAIRS:
                report["omitted"] += 1
                continue
            category, complexity, kind = scope[0]
            parts = sorted(set(off["components"]) | set(on["components"]))

            def counts(a):
                return {k: a[k] for k in ("closed", "accepted", "with_hints")}

            report["pairs"].append(
                {
                    "category": category,
                    "complexity": complexity,
                    "kind": kind,
                    "environment": attempt_environment.public(
                        scope[-1], self.environments
                    ),
                    "disabled": counts(off),
                    "enabled": counts(on),
                    "components": [
                        {
                            "provider": k[0],
                            "model": k[1],
                            "disabled": off["components"].get(k, {}).get("tokens", 0),
                            "enabled": on["components"].get(k, {}).get("tokens", 0),
                        }
                        for k in parts
                    ],
                }
            )
        return report


MAX_LINKS = 8192


class Round(NamedTuple):
    key: tuple
    attempts: tuple
    diagnostics: tuple
    outcome: bool | None
    intact: bool
    assignment: Assignment | None


class Workflows:
    """Hold only join keys and bounded counters, never requests, reports or diffs."""

    def __init__(self):
        self.groups = {}
        self.parents = {}
        self.reviews = defaultdict(list)
        self.environments = {}
        self.rag = RagPairs(self.environments)

        self.members = set()
        self.successors = set()
        self.edges = {}
        self.rounds = {}

    def prepare(self, db, project):
        # A successor has no backward pointer. Read only indexed links before
        # streaming the jobs so it cannot be counted before its predecessor.
        from .store import RETRY_LINKS

        # A read-only archive created before the index was introduced
        # can still be inspected without attempting a schema migration.
        indexed = db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='index' AND name='jobs_retries'"
        ).fetchone()
        sql = (
            RETRY_LINKS
            if indexed
            else RETRY_LINKS.replace("INDEXED BY jobs_retries", "")
        )
        rows = db.execute(sql, (project, MAX_LINKS + 1))
        for i, (source, target) in enumerate(rows):
            if i == MAX_LINKS:
                # Other lab sections remain usable. No partial comparison.
                self.rag.broken = self.rag.overflow = True
                self.members.clear()
                self.edges.clear()
                self.successors.clear()
                return
            self.members.add(source)
            if not isinstance(target, str) or not 0 < len(target) <= 128:
                self.rag.broken = True
                continue
            self.edges[source] = target
            self.successors.add(target)
            self.members.add(target)

    def capture(self, t, key, attempts, outcome, intact, *, diagnostics=()):
        intact = intact and all(d.complete for d in diagnostics)
        _, _, category, complexity, background = key
        link = t.get("advisory")
        if isinstance(link, dict) and link.get("source") and link.get("digest"):
            identity = (link["source"], link.get("branch"))
            self.reviews[identity].append((attempts, diagnostics, intact, t["status"]))
            return
        if background:
            return
        group = (category, complexity, t["kind"])
        judged = (
            outcome is not None
            or t.get("rollback")
            or t["status"] in {"FAILED", "CANCELLED", "REJECTED"}
        )
        tid = t["task_id"]
        identity = (tid, t.get("branch"))
        if self.rag.overflow:
            self._charge(
                group,
                None,
                [identity],
                attempts,
                diagnostics,
                False,
                None,
                settled=False,
            )
            return
        linked = tid in self.members
        if not linked and t.get("retry_id") is not None:
            self.rag.broken = True
        if not linked and not judged and t["status"] not in {"COMPLETED", "APPLIED"}:
            return
        assignment = self.rag.evidence(t, group, attempts)
        if linked:
            # Only linked records are deferred. Never retain prompts or raw logs.
            target = t.get("retry_id")
            if target != self.edges.get(tid):
                self.rag.broken = True
                target = None
            row = {
                k: t.get(k)
                for k in (
                    "task_id",
                    "status",
                    "branch",
                    "repository_id",
                    "base_revision",
                    "created",
                    "history_binding",
                    "history_policy",
                )
            }
            row["retry_id"] = target
            self.rounds[t["project"], t["root"], tid] = (
                row,
                Round(
                    group,
                    tuple(attempts),
                    diagnostics,
                    outcome is True if judged else None,
                    intact,
                    assignment,
                ),
            )
            return
        arm = self.rag.assign(assignment)
        if not judged:
            if arm is not None:
                arm["unjudged"] = True
            return
        self._charge(
            group, arm, [(tid, t.get("branch"))], attempts, diagnostics, intact, outcome
        )

    def _fold_retries(self):
        from . import displacement, lab_metrics

        self.rag.broken |= len(self.members) != len(self.rounds)
        for chain, valid in displacement.chains(self.rounds):
            first, origin = chain[0]
            key = origin.key
            # A fragment after a fork or a missing predecessor is not a new
            # original job, even when the remaining suffix looks complete.
            valid &= len(chain) > 1 and first["task_id"] not in self.successors
            previous = 0
            for n, (job, leg) in enumerate(chain):
                at = job["created"]
                if (
                    not lab_metrics.timestamp(at)
                    or at < previous
                    or leg.key != key
                    or any(
                        job[k] != first[k]
                        for k in (
                            "branch",
                            "repository_id",
                            "base_revision",
                            "history_binding",
                            "history_policy",
                        )
                    )
                    or (
                        n < len(chain) - 1
                        and job["status"] not in ("FAILED", "CANCELLED")
                    )
                ):
                    valid = False
                    break
                previous = at
            if not valid:
                self.rag.broken = True
                for job, leg in chain:
                    self._charge(
                        leg.key,
                        None,
                        [(job["task_id"], job["branch"])],
                        leg.attempts,
                        leg.diagnostics,
                        False,
                        None,
                        settled=False,
                    )
                continue
            self.rag.retries += len(chain) - 1
            arm = self.rag.assign(
                origin.assignment, (leg.assignment for _, leg in chain[1:])
            )
            last, end = chain[-1]
            if end.outcome is None:
                if last["status"] not in {"APPLIED", "COMPLETED"}:
                    self.rag.pending += 1
                if arm is not None:
                    arm["unjudged"] = True
                # Show already measured costs without inventing a delivery.
            self._charge(
                key,
                arm,
                [(job["task_id"], job["branch"]) for job, _ in chain],
                [a for _, leg in chain for a in leg.attempts],
                [d for _, leg in chain for d in leg.diagnostics],
                all(leg.intact for _, leg in chain),
                end.outcome,
                settled=end.outcome is not None,
            )
        self.members.clear()
        self.successors.clear()
        self.edges.clear()
        self.rounds.clear()

    def _charge(
        self,
        key,
        arm,
        identities,
        attempts,
        diagnostics,
        intact,
        outcome,
        *,
        settled=True,
    ):
        if key not in self.groups:
            self.groups[key] = bucket(*key)
        groups = [self.groups[key]]
        if arm is not None:
            groups.append(arm)
        intact = intact and settled
        for group in groups:
            if not settled:
                group["unsettled"] = True
            group["retries"] = group.get("retries", 0) + len(identities) - 1
            group["closed"] += int(settled)
            group["accepted"] += int(outcome is True)
            group["switched"] += int(
                settled
                and len(attempts) > 1
                and len({s.provider for s in attempts}) > 1
            )
            group["covered"] += int(intact)
            for s in attempts:
                add_component(group["components"], s, False)
            for s in diagnostics:
                charge_diagnostic(group, s)
        # Discard per-attempt data immediately. Only the small join key survives.
        parent = [groups, intact]
        for identity in identities:
            self.parents[identity] = parent

    def result(self):
        if self.members:
            self._fold_retries()
        # Advisory rows may precede the parent. Sum every linked round once,
        # including superseded revisions, without treating it as quality evidence.
        for (task, branch), entries in self.reviews.items():
            parent = self.parents.get((task, branch))
            if not parent:
                continue
            groups, intact = parent
            for reviews, diagnostics, recorded, status in entries:
                if intact and (
                    not recorded
                    or status not in {"COMPLETED", "FAILED", "CANCELLED", "REJECTED"}
                ):
                    for group in groups:
                        group["covered"] -= 1
                    parent[1] = intact = False
                for s in reviews:
                    for group in groups:
                        add_component(group["components"], s, True)
                for s in diagnostics:
                    for group in groups:
                        charge_diagnostic(group, s)
        self.reviews.clear()
        self.parents.clear()
        rows = []
        for key in sorted(self.groups):
            group = self.groups[key]
            if self.rag.broken or group.get("unsettled"):
                group["covered"] = 0
            parts = group["components"]
            rows.append(group | {"components": [parts[k] for k in sorted(parts)]})
        return rows

    def rag_report(self):
        # Resolve all linked review costs even if this projection is read first.
        if self.members or self.parents or self.reviews:
            self.result()
        return self.rag.report()

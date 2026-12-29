"""Read-only submission cohorts. No shared cross-project totals or training inputs."""

import asyncio
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field, field_validator

from . import (
    admin,
    attempt_environment,
    displacement,
    lab_lifecycle,
    lab_metrics,
    lab_release,
    lab_sensitivity,
    monitor_history,
    registry,
    retained_analysis,
    supervision,
    trees,
    usage,
    workload_cost,
)
from . import lab_registry as reg
from .policy import Strict, require
from .store import FINAL, Store

DAY = 86400
MAX_JOBS = 8192
MAX_BYTES = 24 * 1024**2
MAX_COMPONENTS = 512
MAX_SAFE = 2**53 - 1
STAGES = ("initial", "repeat", "review", "diagnostic")


class Selection(Strict):
    projects: list[reg.ID] = Field(min_length=1, max_length=4)
    days: Literal[7, 30, 90]
    lag: Literal[0, 7, 30]

    @field_validator("days", "lag", mode="before")
    @classmethod
    def whole_days(cls, value):
        if type(value) is not int:
            raise ValueError("whole days required")
        return value


def scope(e, project):
    root = registry.verify(e, project)
    policy = e.project(project)
    require(root == policy.root, "different registration")
    return (
        reg.scope(e, project),
        str(root),
        admin.identity(root),
        trees.digest(sorted(policy.exclude)),
    )


def accepted_at(t):
    if t["kind"] == "task":
        return next(
            (
                at
                for at, state, _ in reversed(t.get("history", []))
                if state == "APPLIED"
            ),
            None,
        )
    return supervision.record(t).get("at")


def stratum(t):
    """Private initial conditions. Git content and the individual task may differ."""
    first = next(iter(t.get("attempts") or ()), None)
    if not first or not isinstance(first, dict):
        return None
    version = first.get("profile_version")
    fields = tuple(
        t.get(k) for k in ("repository_id", "branch", "role", "mode", "risk")
    )
    if not (
        all(fields)
        and type(version) is int
        and version >= 0
        and "rag_assigned" in first
        and first.get("assigned_base")
        and first["assigned_base"] == t.get("base_revision")
    ):
        return None
    return (
        *fields,
        version,
        first["rag_assigned"],
        first.get("provider"),
        usage.attribution(first),
        lab_metrics.group(t, first, len(t["attempts"]) == 1)[1],
        attempt_environment.key(first),
        bool(t.get("local_only")),
        bool(t.get("static_read")),
        bool(t.get("shared_scope")),
        len(t.get("paths") or ()),
        trees.digest(
            [
                t.get(k)
                for k in (
                    "required_skills",
                    "required_tools",
                    "required_capabilities",
                    "restrictions",
                )
            ]
        ),
    )


class AssignmentCosts:
    """Private sufficient statistics, never returned as individual cells."""

    def __init__(self):
        self.submitted = 0
        self.accepted = 0
        self.tokens = Counter()
        self.environments = defaultdict(Counter)
        self.unknown_diagnostic = False
        self.extremes = lab_sensitivity.Extremes()
        self.objective = Counter()

    def add(self, provider, model, stage, amount):
        self.tokens[provider, model, stage] += amount
        self.objective[provider, model] += amount

    def stage_total(self, pair):
        return sum(self.tokens[(*pair, stage)] for stage in STAGES)

    def matched_environments(self, other):
        # The number of retries and reviews is part of the measured outcome.
        # Match the distribution of runtimes within each provider/model/role,
        # without requiring the same number of attempts per submission.
        if self.environments.keys() != other.environments.keys():
            return False
        for role, left in self.environments.items():
            right = other.environments[role]
            if left.keys() != right.keys():
                return False
            if len(left) > 1:
                a, b = left.total(), right.total()
                if any(n * b != right[env] * a for env, n in left.items()):
                    return False
        return True


class Costs:
    def __init__(self, diagnostics=None):
        self.diagnostics = diagnostics
        self.parts = {}
        self.environments = set()
        self.gaps = set()

    def charge(self, t, legacy, review=False, *, cell=None, retry=False):
        attempts = lab_metrics.valid_attempts(t)
        if not lab_lifecycle.ledger_intact(t, attempts):
            self.gaps.add("ledger")
        for i, original in enumerate(attempts):
            a = original
            if (
                a["provider"] == "codex"
                and a.get("transport_usage") is None
                and lab_metrics.elapsed(a.get("at"), a.get("end")) is not None
            ):
                a = usage.with_legacy_counts(
                    a, attempts, i, legacy.get(t["task_id"], ())
                )
            amount, complete = usage.measurement(a)
            if not complete:
                self.gaps.add("usage")
            model = lab_metrics.group(t, a, i == len(attempts) - 1)[1]
            attr = usage.attribution(a)
            if model == "UNKNOWN" or attr.comparison in (
                "UNKNOWN",
                "MISMATCH",
                "MIXED",
            ):
                self.gaps.add("model")
            env = attempt_environment.key(a)
            if not env:
                self.gaps.add("environment")
            identity = (a["provider"], model, attr.evidence, attr.observed, env, review)
            self.environments.add(identity)
            if cell is not None:
                cell.environments[a["provider"], model, review][
                    attr.evidence, attr.observed, env
                ] += 1
                if complete:
                    # A failed review is still one review. Retries, including
                    # takeovers, are charged to the provider that did the work.
                    stage = (
                        "review" if review else "repeat" if retry or i else "initial"
                    )
                    cell.add(a["provider"], model, stage, amount)
            spend = lab_lifecycle.Spend(
                a["provider"], model, amount, complete, a.get("failed") is True
            )
            lab_lifecycle.add_component(self.parts, spend, review)
            part = self.parts[spend.provider, model]
            part["observed_model"] = part.get("observed_model", 0) + int(
                attr.observed != "UNKNOWN"
            )
            require(part["tokens"] <= MAX_SAFE, "unsafe sum")
        receipts, bound = lab_lifecycle.diagnostic_evidence(t, self.diagnostics)
        if not bound:
            self.gaps.add("ledger")
        for spend in receipts:
            if spend.runtime is None:
                self.gaps.add("environment")
            if not spend.complete:
                self.gaps.add("usage")
            if spend.model == "UNKNOWN":
                self.gaps.add("model")
            if cell is not None:
                if spend.runtime is None:
                    cell.unknown_diagnostic = True
                else:
                    cell.environments[
                        spend.provider, spend.model, "diagnostic", review
                    ][spend.runtime] += 1
                    if spend.complete:
                        cell.add(
                            spend.provider, spend.model, "diagnostic", spend.observed
                        )
            self.environments.add(
                (spend.provider, spend.model, "diagnostic", spend.runtime)
            )
            lab_lifecycle.add_component(self.parts, spend, False)
            part = self.parts[spend.provider, spend.model]
            part["observed_model"] = part.get("observed_model", 0) + int(
                spend.model != "UNKNOWN"
            )
            require(part["tokens"] <= MAX_SAFE, "unsafe sum")
        return [a["provider"] for a in attempts]

    def components(self):
        for key in sorted(self.parts):
            part = self.parts[key].copy()
            for field in ("", "review_", "failed_"):
                if not part[field + "reported"]:
                    part[field + "tokens"] = None
            yield part


class Period(Costs):
    def __init__(self, diagnostics=None):
        super().__init__(diagnostics)
        self.totals = dict.fromkeys(
            (
                "objectives",
                "retries",
                "open",
                "unjudged",
                "accepted",
                "first_pass",
                "reworked",
                "switched",
                "rollbacks",
                "proposals",
                "reviews",
                "covered",
                "retained",
                "retention_gaps",
            ),
            0,
        )
        self.times = []
        self.cells = defaultdict(AssignmentCosts)
        self.missing = Counter()
        self.ready = 0
        self.extremes = lab_sensitivity.Extremes()

    def record(self, chain, reviews, legacy, valid, pin, *, known_scope=True):
        # Record gaps once per original submission, including every early
        # exit. Different gaps may apply to the same submission.
        aggregate, self.gaps = self.gaps, set()
        initial = stratum(chain[0])
        if not initial or not known_scope:
            self.gaps.add("scope")
        cell = self.cells[initial]
        cell.submitted += 1
        accepted_before = cell.accepted
        self._record(chain, reviews, legacy, valid, pin, cell)
        if not self.gaps:
            accepted = cell.accepted > accepted_before
            cell.extremes.observe(cell.objective, accepted)
            self.extremes.observe(cell.objective, accepted)
        cell.objective.clear()
        self.missing.update(self.gaps)
        self.ready += int(not self.gaps)
        self.gaps |= aggregate

    def _record(self, chain, reviews, legacy, valid, pin, cell):
        t, last = chain[0], chain[-1]
        totals = self.totals
        totals["objectives"] += 1
        totals["retries"] += len(chain) - 1
        totals["rollbacks"] += int(bool(last.get("rollback")))
        start = t["created"]
        providers = []
        if not valid:
            self.gaps.add("ledger")
        for job in chain:
            if (
                not lab_metrics.timestamp(job.get("created"))
                or job["created"] < start
                or any(
                    job.get(k) != t.get(k)
                    for k in (
                        "kind",
                        "category",
                        "complexity",
                        "repository_id",
                        "base_revision",
                        "branch",
                    )
                )
                or (job is not last and job["status"] not in ("FAILED", "CANCELLED"))
            ):
                valid = False
                self.gaps.add("ledger")
            providers.extend(self.charge(job, legacy, cell=cell, retry=job is not t))
            linked = reviews.pop(job["task_id"], [])
            rating = job.get("codex_rating")
            if rating and not any(r["task_id"] == rating.get("task") for r in linked):
                self.gaps.add("ledger")
            verified = []
            for r in linked:
                totals["reviews"] += 1
                self.charge(r, legacy, True, cell=cell)
                link = r["advisory"]
                if (
                    r["status"] in displacement.REVIEW_CLOSED
                    and job.get("branch")
                    and job.get("base_revision")
                    and job.get("repository_id")
                    and link.get("branch") == job.get("branch") == r.get("branch")
                    and link.get("base")
                    == job.get("base_revision")
                    == r.get("base_revision")
                    and job.get("repository_id") == r.get("repository_id")
                ):
                    verified.append(r)
                else:
                    self.gaps.add("ledger")
        totals["switched"] += int(len(set(providers)) > 1)
        closed = last["status"] in FINAL or (
            last["status"] == "COMPLETED" and last["kind"] != "task"
        )
        totals["covered"] += int(
            closed and self.gaps.isdisjoint(("usage", "ledger", "model"))
        )
        reworked = len(chain) > 1 or any(job.get("iterations", 0) > 0 for job in chain)
        totals["reworked"] += int(reworked)
        if not closed:
            totals["open"] += 1
            self.gaps.add("open")
            return
        if last["status"] == "PROPOSAL_ACCEPTED":
            totals["proposals"] += 1
            return
        decision = None
        decided = None
        if (
            valid
            and last["status"] == "COMPLETED"
            and last["kind"] in supervision.READ
            and displacement.archived(last, linked)
        ):
            record = retained_analysis.historical(last, verified, pin)
            if record:
                decision, decided = record
                totals["retained"] += 1
            else:
                totals["retention_gaps"] += 1
        elif valid:
            decision = displacement.outcome(last, verified)
            if decision:
                decided = accepted_at(last)
        if decision is None:
            totals["unjudged"] += 1
            self.gaps.add("unjudged")
        elif decision:
            totals["accepted"] += 1
            cell.accepted += 1
            totals["first_pass"] += int(
                not reworked
                and len(last.get("attempts") or ()) == 1
                and last["attempts"][0].get("failed") is False
                and all(check.get("exit") == 0 for check in last.get("tests") or ())
            )
            elapsed = lab_metrics.elapsed(start, decided)
            if elapsed is not None:
                self.times.append(elapsed)

    def report(self):
        c = self.totals
        pending = c["open"] + c["unjudged"]
        accepted = c["accepted"]
        settled = c["objectives"] - pending
        if settled < lab_metrics.MIN_OUTCOMES or accepted < lab_lifecycle.MIN_ACCEPTED:
            self.gaps.add("small")
        parts = list(self.components())
        intact = self.gaps.isdisjoint(("ledger", "model", "usage")) and not c["open"]
        for part in parts:
            known = part["tokens"]
            possible = accepted + pending
            part["lower"] = (
                known / possible
                if known is not None
                and possible
                and self.gaps.isdisjoint(("model", "ledger"))
                else None
            )
            part["upper"] = known / accepted if accepted and intact else None
            part["per_accepted"] = part["upper"] if not pending else None
            # One provider can have complete meters even when a different
            # provider has none. This is a per-window observation only.
            if (
                self.gaps == {"usage"}
                and accepted
                and not pending
                and part["complete"] == part["attempts"]
                and known is not None
            ):
                part["model_only_per_accepted"] = known / accepted
        return c | {
            "eligibility": {
                "ready": self.ready,
                "gaps": dict(sorted(self.missing.items())),
            },
            "settled": settled,
            "acceptance_interval": lab_metrics.wilson(accepted, settled),
            "acceptance_seconds": lab_metrics.distribution(self.times),
            "components": parts,
            "gaps": sorted(self.gaps),
        }


def changes(previous, current, *, standardize):
    """Split T/A into changes in stage spend per submission and acceptance.

    Match the populations used by the comparison, never average per-cell
    ratios. Preserve exact arithmetic through cancellation of large terms.
    """
    base = previous.totals["objectives"]
    count = base if standardize else current.totals["objectives"]
    accepted = Fraction()
    old_tokens, new_tokens = Counter(), Counter()
    for key, old in previous.cells.items():
        new = current.cells[key]
        old_tokens.update(old.tokens)
        weight = Fraction(old.submitted, new.submitted) if standardize else 1
        accepted += weight * new.accepted
        for stage_key, amount in new.tokens.items():
            new_tokens[stage_key] += weight * amount

    # Average the two possible orders of changing spend and acceptance.
    old_ratio = Fraction(base, previous.totals["accepted"])
    new_ratio = count / accepted
    multiplier = (old_ratio + new_ratio) / 2
    components = []
    for provider, model in sorted(previous.parts):
        prior = later = Fraction()
        effects = {}
        for stage in STAGES:
            key = provider, model, stage
            x = Fraction(old_tokens[key], base)
            y = Fraction(new_tokens[key], count)
            prior += x
            later += y
            effects[stage] = (y - x) * multiplier
        effects["acceptance"] = (new_ratio - old_ratio) * (prior + later) / 2
        before, after = prior * old_ratio, later * new_ratio
        require(
            before
            == Fraction(
                previous.parts[provider, model]["tokens"], previous.totals["accepted"]
            ),
            "incomplete stage accounting",
        )
        if not standardize:
            require(
                after
                == Fraction(
                    current.parts[provider, model]["tokens"], current.totals["accepted"]
                ),
                "incomplete stage accounting",
            )
        part = {
            "provider": provider,
            "model": model,
            "change": float(after - before),
            "sensitivity": lab_sensitivity.direction(
                previous,
                current,
                (provider, model),
                before,
                after,
                weighted_accepted=accepted if standardize else None,
            ),
            "contributions": {k: float(v) for k, v in effects.items()},
        }
        if standardize:
            part.update(previous=float(before), estimate=float(after))
        components.append(part)
    return components, float(accepted / count)


def fixed_mix(previous, current):
    """Apply previous submission weights to both numerators and denominator.

    Caller checks complete ledgers, identical cell and runtime support and
    changed shares. Only matched cells are allowed, never drop rare work.
    """
    sides = (previous, current)
    if any(
        cell.submitted < lab_metrics.MIN_OUTCOMES
        or cell.accepted < lab_lifecycle.MIN_ACCEPTED
        for side in sides
        for cell in side.cells.values()
    ):
        return {"status": "SPARSE"}
    components, estimated_acceptance = changes(previous, current, standardize=True)
    return {
        "status": "ESTIMATE",
        "strata": len(previous.cells),
        "previous_acceptance": previous.totals["accepted"]
        / previous.totals["objectives"],
        "estimated_acceptance": estimated_acceptance,
        "components": components,
    }


def compare(key, periods):
    previous, current = periods
    left, right = previous.report(), current.report()
    gaps = previous.gaps | current.gaps
    if "UNKNOWN" in key:
        gaps.add("scope")
    adjusted = None
    if previous.cells.keys() != current.cells.keys():
        if not gaps:
            adjusted = {"status": "DIFFERENT_ASSIGNMENTS"}
        gaps.add("mix")
    elif any(
        cell.unknown_diagnostic for side in periods for cell in side.cells.values()
    ):
        gaps.add("environment")
        if gaps == {"environment"}:
            adjusted = {"status": "UNVERIFIED_DIAGNOSTIC"}
    elif previous.environments != current.environments or any(
        not old.matched_environments(current.cells[k])
        for k, old in previous.cells.items()
    ):
        if not gaps:
            adjusted = {"status": "DIFFERENT_ENVIRONMENTS"}
        gaps.add("mix")
    elif any(
        old.submitted * right["objectives"]
        != current.cells[k].submitted * left["objectives"]
        for k, old in previous.cells.items()
    ):
        if not gaps:
            adjusted = fixed_mix(previous, current)
        gaps.add("mix")
    deltas = []
    if not gaps:
        require(previous.parts.keys() == current.parts.keys(), "unpaired component")
        deltas, _ = changes(previous, current, standardize=False)
    return {
        "category": key[0],
        "complexity": key[1],
        "kind": key[2],
        "previous": left,
        "current": right,
        "gaps": sorted(gaps),
        "deltas": deltas,
        **({"fixed_mix": adjusted} if adjusted else {}),
    }


def project_rows(
    pid,
    jobs,
    legacy,
    start,
    middle,
    end,
    *,
    incomplete=False,
    pin=None,
    diagnostics=None,
):
    parents = {}
    reviews = defaultdict(list)
    overhead = defaultdict(lambda: Costs(diagnostics))
    groups = defaultdict(lambda: (Period(diagnostics), Period(diagnostics)))

    def period(t):
        nonlocal incomplete
        at = t.get("created")
        if not lab_metrics.timestamp(at):
            incomplete = True
        elif start <= at < end:
            return int(at >= middle)
        return None

    for job in jobs:
        purpose = workload_cost.source(job)
        if purpose == "PRIMARY":
            parents[pid, job["root"], job["task_id"]] = (job,)
        elif purpose in ("CHANGE_REVIEW", "ANALYSIS_REVIEW"):
            reviews[job["advisory"]["source"]].append(job)
        elif (index := period(job)) is not None:
            overhead[purpose, index].charge(job, legacy, purpose == "REVIEW")
            incomplete |= purpose == "UNKNOWN"

    for records, valid in displacement.chains(parents):
        chain = [record[0] for record in records]
        first = chain[0]
        if not valid:
            incomplete = True
        index = period(first)
        if index is None:
            for job in chain:
                reviews.pop(job["task_id"], None)
            continue
        category, complexity = lab_metrics.group(
            first, {"provider": "unassigned"}, False
        )[2:4]
        group = groups[category, complexity, first["kind"]][index]
        group.record(
            chain,
            reviews,
            legacy,
            valid,
            pin,
            known_scope="UNKNOWN" not in (category, complexity, first["kind"]),
        )

    for entries in reviews.values():
        for job in entries:
            if (index := period(job)) is not None:
                overhead["UNLINKED", index].charge(job, legacy, True)
                incomplete = True
    if incomplete:
        for pair in groups.values():
            for side in pair:
                side.gaps.add("ledger")
                side.totals["covered"] = 0
                side.ready = 0
                if side.totals["objectives"]:
                    side.missing["ledger"] = side.totals["objectives"]
    require(
        sum(len(x.parts) for pair in groups.values() for x in pair)
        + sum(len(x.parts) for x in overhead.values())
        <= MAX_COMPONENTS,
        "too many groups",
    )
    return {
        "project": pid,
        "incomplete": incomplete,
        "groups": [compare(k, groups[k]) for k in sorted(groups)],
        "background": [
            {
                "purpose": key[0],
                "period": key[1],
                "components": list(cost.components()),
                "gaps": sorted(cost.gaps),
            }
            for key, cost in sorted(overhead.items())
        ],
    }


def scoped_jobs(reader, pid, pin, start):
    _, root, binding, policy = pin
    jobs = {}
    blocked = set()
    incomplete = False
    cursor = reader.db.execute(
        "SELECT id,body FROM jobs WHERE project=? LIMIT ?", (pid, MAX_JOBS + 1)
    )
    remaining = MAX_BYTES
    for i, (ident, body) in enumerate(cursor):
        remaining -= len(body.encode())
        require(i < MAX_JOBS and remaining >= 0, "history too large")
        t = json.loads(body)
        if not (
            t.get("project") == pid
            and t.get("task_id") == ident
            and t.get("root") == root
            and t.get("kind") in lab_metrics.WORK_KINDS
        ):
            continue
        if not (
            t.get("history_binding") == binding
            and t.get("history_policy") == policy
            and (not t.get("shared_scope") or t.get("scope_policy") == policy)
        ):
            # A missing submission or later review can bias both windows.
            # Do not expose counts, identities, or costs from unbound rows.
            at = t.get("created")
            if t.get("retry_id"):
                blocked.add(t["retry_id"])
            if not lab_metrics.timestamp(at) or at >= start:
                incomplete = True
            continue
        jobs[ident] = t
    # A successor never becomes a new objective when its initial assignment
    # predates the policy or the window. Quarantine its entire visible suffix.
    pending = list(blocked)
    while pending:
        t = jobs.pop(pending.pop(), None)
        if t:
            incomplete = True
            if (target := t.get("retry_id")) and target not in blocked:
                blocked.add(target)
                pending.append(target)
    return [
        t
        for t in jobs.values()
        if (t.get("advisory") or {}).get("source") not in blocked
    ], incomplete


def read(cfg, pins, selection):
    reader = Store(cfg, read_only=True)
    with closing(reader.db), lab_release.snapshot(reader):
        reader.db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_BYTES)
        now = time.time()
        end = (int(now) // DAY - selection.lag) * DAY
        middle = end - selection.days * DAY
        start = middle - selection.days * DAY
        results = []
        for pid, pin in pins.items():
            require(reg.scope(reader, pid) == pin[0], "changed repository")
            jobs, incomplete = scoped_jobs(reader, pid, pin, start)
            legacy = {}
            if any(
                a["provider"] == "codex" and a.get("transport_usage") is None
                for t in jobs
                for a in lab_metrics.valid_attempts(t)
            ):
                legacy = lab_metrics.legacy_codex_usage(
                    reader, pid, limit=MAX_JOBS, byte_limit=MAX_BYTES
                )
            results.append(
                project_rows(
                    pid,
                    jobs,
                    legacy,
                    start,
                    middle,
                    end,
                    incomplete=incomplete,
                    pin=pin[1:],
                    diagnostics=lab_lifecycle.diagnostic_costs(reader.db, pid),
                )
            )
            del jobs
        reader.assert_current()
        return {
            "version": 1,
            "observed_at": now,
            "start": start,
            "middle": middle,
            "end": end,
            "minimum": lab_metrics.MIN_OUTCOMES,
            "minimum_accepted": lab_lifecycle.MIN_ACCEPTED,
            "projects": results,
        }


def mount(app, e, auth, config):
    lock = asyncio.Lock()

    @app.post("/api/lab/periods/compare")
    async def report(r: Request):
        auth.check(r, True)
        if lock.locked():
            raise HTTPException(429, "Busy")
        try:
            async with lock:
                op = Selection.model_validate(
                    json.loads(await r.body(), object_pairs_hook=reg.unique)
                )
                require(len(set(op.projects)) == len(op.projects), "duplicate project")

                def bindings():
                    auth.check(r, True)
                    config()
                    e.assert_current()
                    return {pid: scope(e, pid) for pid in op.projects}

                pins = bindings()
                data = await monitor_history.offload(read, e.cfg, pins, op)
                require(bindings() == pins, "changed policy")
                return data
        except (
            ValueError,
            OSError,
            RuntimeError,
            sqlite3.Error,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            raise HTTPException(409, "Unavailable comparison") from None

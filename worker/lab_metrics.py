"""Read-only agent statistics and offline replay of independently judged rankings."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import Field, ValidationError, model_validator

from . import (
    attempt_environment,
    delivery,
    lab_lifecycle,
    retained_analysis,
    supervision,
    usage,
    workload_cost,
)
from .lab_rank_driver import METRIC_NAMES as METRIC_NAMES  # noqa: PLC0414
from .lab_rank_driver import average_precision as average_precision  # noqa: PLC0414
from .lab_rank_driver import compare_rankings as compare_rankings  # noqa: PLC0414
from .lab_rank_driver import distribution as distribution  # noqa: PLC0414
from .lab_rank_driver import ranking_metrics as ranking_metrics  # noqa: PLC0414
from .policy import Strict
from .profiles import Category

MIN_OUTCOMES = 20
Z_95 = 1.959963984540054
REVIEW_ROLES = workload_cost.REVIEW_ROLES
WORK_KINDS = {"task", "analyze", "research", "plan"}
PROVIDER_ID = re.compile(r"[a-z][a-z0-9_-]{0,30}")
MODEL_ID = usage.MODEL_ID
CATEGORY_NAMES = frozenset(get_args(Category))


def wilson(successes, observations):
    """95% Wilson score interval for independently evaluated outcomes."""
    if not observations:
        return None, None
    rate = successes / observations
    adjustment = Z_95**2 / observations
    center = (rate + adjustment / 2) / (1 + adjustment)
    radius = Z_95 * math.sqrt((rate * (1 - rate) + adjustment / 4) / observations)
    radius /= 1 + adjustment
    return max(0.0, center - radius), min(1.0, center + radius)


def timestamp(value):
    return type(value) in (float, int) and 0 < value < 10**12


def elapsed(start, end):
    return end - start if timestamp(start) and timestamp(end) and end >= start else None


def valid_attempts(t):
    return [
        item
        for item in t.get("attempts") or ()
        if isinstance(item, dict)
        and isinstance(item.get("provider"), str)
        and item["provider"] != "unassigned"
        and PROVIDER_ID.fullmatch(item["provider"])
    ]


def group(t, attempt, last):
    provider = attempt["provider"]
    model = attempt.get("model", attempt.get("assigned_model"))
    if model is None and last and t.get("owner") == provider:
        model = t.get("model")
    model = usage.request_label(attempt) or usage.safe_model(model)
    if usage.conflict(attempt):
        model = "UNKNOWN"
    category = t.get("category")
    complexity = t.get("complexity")
    return (
        provider,
        model,
        category if category in CATEGORY_NAMES else "UNKNOWN",
        complexity if complexity in {"small", "normal", "large"} else "UNKNOWN",
        bool(t.get("advisory") or t.get("order_digest") or t.get("triage")),
    )


def new_cohort(key):
    provider, model, category, complexity, background = key
    return dict.fromkeys(
        (
            "tasks",
            "provider_tasks",
            "accepted",
            "first_pass",
            "reworked",
            "failed",
            "failovers",
            "known_tokens",
            "measured_attempts",
            "attempts",
            "failed_attempts",
            "timeout_attempts",
            "successful_attempts",
            "completed",
            "cancelled",
            "rejected",
            "integrated",
            "tested",
            "tests_passed",
            "rollbacks",
            "outcome_samples",
            "first_pass_samples",
            "timed_attempts",
            "acceptance_timed",
            "review_timed",
            "review_attempts",
            "review_known_tokens",
            "fully_measured_attempts",
            "accepted_measured",
            "accepted_measured_tokens",
            "known_context_bytes",
            "context_attempts",
        ),
        0,
    ) | {
        "provider": provider,
        "model": model,
        "category": category,
        "complexity": complexity,
        "background": background,
        "seconds": 0.0,
        "acceptance_seconds": 0.0,
        "review_seconds": 0.0,
    }


measurement = usage.measurement


def accumulate_attempt(row, a, t, switched, observed, complete):
    delivery.record(row, a)
    pairs = row.setdefault("model_pairs", {})
    pair = usage.attribution(a)
    pairs[pair] = pairs.get(pair, 0) + 1
    row["attempts"] += 1
    row["failovers"] += int(switched)
    wall = elapsed(a.get("at"), a.get("end"))
    workload_cost.record(row, t, a, observed, complete, wall)
    if wall is not None:
        row["timed_attempts"] += 1
        row["seconds"] += wall
    row["failed_attempts"] += int(a.get("failed") is True)
    row["successful_attempts"] += int(wall is not None and a.get("failed") is False)
    row["timeout_attempts"] += int(a.get("reason") == "timeout")
    review = t.get("role") in REVIEW_ROLES
    row["review_attempts"] += int(review)
    if observed is not None:
        row["measured_attempts"] += 1
        row["known_tokens"] += observed
        row["fully_measured_attempts"] += int(complete)
        if review:
            row["review_known_tokens"] += observed
    provided = a.get("input_bytes")
    if type(provided) is int and provided >= 0:
        row["context_attempts"] += 1
        row["known_context_bytes"] += provided


def verified_integration(t):
    decision = t.get("decision") or {}
    checks = t.get("tests") or []
    authors = sorted(set(t.get("authors") or []))
    revision = t.get("result_revision")
    last = checks[-1] if checks else {}
    return bool(
        t.get("status") == "APPLIED"
        and t.get("commit")
        and not t.get("rollback")
        and authors
        and decision.get("reviewer")
        and decision["reviewer"] not in authors
        and decision["reviewer"] != t.get("owner")
        and decision.get("authors") == authors
        and decision.get("task") == t["task_id"]
        and decision.get("branch") == t.get("branch")
        and decision.get("base") == t.get("base_revision")
        and decision.get("repository") == t.get("repository_id")
        and revision
        and revision == decision.get("result") == t.get("approval") == t.get("tested")
        and last.get("revision") == revision
        and type(last.get("exit")) is int
        and last["exit"] == 0
        and timestamp(last.get("at"))
        and decision.get("test_at") == last["at"]
    )


def verified_outcome(t, provider, *, pin=None):
    """Return accepted truth value and timestamp only for a durable decision."""
    if t.get("owner") != provider:
        return None, None
    if t.get("kind") == "task":
        if t.get("phase") != "task" or t.get("authors") != [provider]:
            return None, None
        if verified_integration(t):
            return True, t["decision"].get("at")
        if t.get("status") == "REJECTED" or t.get("rollback"):
            return False, None
    elif t.get("cleaned") and t.get("operator_rating"):
        return retained_analysis.historical(t, (), pin) or (None, None)
    elif supervision.assessable(t):
        decision = t.get("operator_rating") or {}
        if decision.get("stamp") == supervision.stamp(t):
            value = decision.get("value")
            if type(value) is int and value in (-1, 1):
                return value == 1, decision.get("at")
    return None, None


def accumulate_task(row, t, complete_tokens, *, mixed_environment=False, pin=None):
    # A previous executor remains in attempt totals. The task outcome belongs to
    # the final executor. Acceptance also requires a single attributable author.
    status = t.get("status")
    row["completed"] += int(
        status
        in {
            "COMPLETED",
            "REVIEW_PENDING",
            "APPROVED",
            "APPLYING",
            "APPLIED",
            "PROPOSAL_ACCEPTED",
        }
    )
    row["failed"] += int(status == "FAILED")
    row["cancelled"] += int(status == "CANCELLED")
    row["rejected"] += int(status == "REJECTED")
    row["integrated"] += int(status == "APPLIED")
    row["rollbacks"] += int(bool(t.get("rollback")))
    reworked = t.get("iterations", 0) > 0
    row["reworked"] += int(reworked)
    checks = [
        check["exit"]
        for check in t.get("tests") or ()
        if type(check.get("exit")) is int
    ]
    row["tested"] += len(checks)
    row["tests_passed"] += checks.count(0)
    accepted, decided = verified_outcome(t, row["provider"], pin=pin)
    # Keep the verified lifecycle outcome for workflows. A switch of this
    # author's environment cannot establish either environment's quality.
    if accepted is None or mixed_environment:
        return accepted
    row["outcome_samples"] += 1
    row["first_pass_samples"] += 1
    if not accepted:
        return accepted
    row["accepted"] += 1
    row["first_pass"] += int(not reworked and all(code == 0 for code in checks))
    if complete_tokens is not None:
        row["accepted_measured"] += 1
        row["accepted_measured_tokens"] += complete_tokens
    wait = elapsed(t.get("created"), decided)
    if wait is not None:
        row["acceptance_timed"] += 1
        row["acceptance_seconds"] += wait
    review_wait = next(
        (
            delay
            for stamp, state, _ in reversed(t.get("history") or ())
            if state == "REVIEW_PENDING"
            and (delay := elapsed(stamp, decided)) is not None
        ),
        None,
    )
    if review_wait is not None:
        row["review_timed"] += 1
        row["review_seconds"] += review_wait

    return True


def legacy_codex_usage(e, pid, *, limit=None, byte_limit=None):
    # The current ledger already contains measured transport. Older Codex
    # workers recorded the official counters only on their completion event.
    observed = defaultdict(list)
    events = e.db.execute(
        """SELECT task_id,timestamp,sanitized_payload FROM events
        WHERE project_id=? AND source='codex' AND event_type='TURN_COMPLETED'
        AND task_id IS NOT NULL AND dedupe IS NULL ORDER BY event_id LIMIT ?""",
        (pid, limit + 1 if limit is not None else -1),
    )
    for count, (task, at, payload) in enumerate(events, 1):
        if limit is not None and count > limit:
            raise ValueError("history too large")
        if byte_limit is not None:
            byte_limit -= len(payload.encode())
            if byte_limit < 0:
                raise ValueError("history too large")
        observed[task].append((at, json.loads(payload)))
    return observed


def cohorts(e, pid, *, workflows=None, skills=None):
    """Project-scoped attempt totals and historical evidence, with no side effects."""
    registered = e.db.execute("SELECT root FROM registry WHERE id=?", (pid,)).fetchone()
    if registered is None:
        return []
    rows = {}
    pin = None
    legacy = None
    environments = workflows.environments if workflows is not None else {}
    # Stable, indexed order for bounded evidence even after INSERT OR REPLACE.
    sql = "SELECT id,body FROM jobs WHERE project=?"
    if skills is not None:
        sql += " AND id IS NOT NULL ORDER BY id"
    # Open the job cursor before resolving links and diagnostic receipts.
    # A nonempty cursor pins the same SQLite WAL view across these reads.
    jobs = e.db.execute(sql, (pid,))
    diagnostics = None
    if workflows is not None:
        workflows.prepare(e.db, pid)
        try:
            diagnostics = lab_lifecycle.diagnostic_costs(e.db, pid)
        except usage.TriageLimit:
            # Keep provider totals available but withhold lifecycle averages.
            pass
    for ident, body in jobs:
        t = json.loads(body)
        if (
            t.get("project") != pid
            or t.get("task_id") != ident
            or t.get("root") != registered[0]
            or t.get("kind") not in WORK_KINDS
        ):
            continue
        attempts = valid_attempts(t)
        if skills is not None and attempts:
            skills.capture(t, attempts)
        if not attempts:
            # Infer only the number of legacy attempts with one known executor.
            owner = t.get("owner")
            if (
                not isinstance(owner, str)
                or owner == "unassigned"
                or not PROVIDER_ID.fullmatch(owner)
            ):
                owner = "unassigned"
            attempts = [
                {"provider": owner, "at": stamp}
                for stamp, state, _ in t.get("history") or ()
                if state == "RUNNING" and owner != "unassigned"
            ]
        previous = None
        involved = set()
        providers = set()
        full_tokens = 0
        spend = []
        complete_lifecycle = lab_lifecycle.ledger_intact(t, attempts)
        for index, a in enumerate(attempts):
            last = index == len(attempts) - 1
            labels = group(t, a, last)
            environment = attempt_environment.key(a)
            key = (*labels, environment)
            if key not in rows:
                rows[key] = new_cohort(labels) | {
                    "environment": attempt_environment.public(environment, environments)
                }
            row = rows[key]
            if key not in involved:
                row["tasks"] += 1
                involved.add(key)
            provider = a["provider"]
            # Provider rollups count a task once even after a model switch.
            if provider not in providers:
                row["provider_tasks"] += 1
                providers.add(provider)
            if (
                provider == "codex"
                and a.get("transport_usage") is None
                and elapsed(a.get("at"), a.get("end")) is not None
            ):
                if legacy is None:
                    legacy = legacy_codex_usage(e, pid)
                a = usage.with_legacy_counts(
                    a, attempts, index, legacy.get(t["task_id"], ())
                )
            observed, complete = measurement(a)
            if workflows is not None:
                spend.append(
                    lab_lifecycle.Spend(
                        provider, key[1], observed, complete, a.get("failed") is True
                    )
                )
            accumulate_attempt(
                row,
                a,
                t,
                previous is not None and previous != provider,
                observed,
                complete,
            )
            previous = provider
            if complete:
                full_tokens += observed
            else:
                complete_lifecycle = False
            if last:
                # A cross-provider lifecycle has no single provider/model token
                # denominator. Its attempt spend remains in the relevant rows.
                complete_tokens = (
                    full_tokens if complete_lifecycle and len(involved) == 1 else None
                )
                mixed = any(
                    previous[0] == provider and previous[-1] != environment
                    for previous in involved
                )
                if t.get("cleaned") and t.get("assessment_v1") and pin is None:
                    pin = retained_analysis.grant(e, pid) or ()
                outcome = accumulate_task(
                    row, t, complete_tokens, mixed_environment=mixed, pin=pin
                )
        if workflows is not None:
            if attempts:
                final = labels
            else:
                final = group(t, {"provider": owner}, True)
                outcome = None
            if (
                outcome is None
                and t["kind"] == "task"
                and t.get("phase") == "task"
                and verified_integration(t)
            ):
                # Multi-author delivery, no single-provider quality credit.
                outcome = True
            receipts, bound = lab_lifecycle.diagnostic_evidence(t, diagnostics)
            workflows.capture(
                t,
                final,
                spend,
                outcome,
                complete_lifecycle and diagnostics is not None and bound,
                diagnostics=receipts,
            )

    if pin and pin != retained_analysis.grant(e, pid):
        raise ValueError("project grant changed")
    for row in rows.values():
        row["model_pairs"] = [
            pair._asdict() | {"attempts": count}
            for pair, count in sorted(row["model_pairs"].items())
        ]
        n = row["outcome_samples"]
        row["lower"], row["upper"] = wilson(row["accepted"], n)
        row["sufficient_evidence"] = n >= MIN_OUTCOMES
    return [rows[key] for key in sorted(rows)]


OpaqueID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Grade = Annotated[float, Field(ge=0, le=5, allow_inf_nan=False)]
Duration = Annotated[float, Field(ge=0, le=10**9, allow_inf_nan=False)]
MAX_FILE = 8 * 1024**2
MAX_RANK = 200


class Provenance(Strict):
    origin: Literal["user_provided", "licensed_independent"]
    judgment: Literal["human", "objective"]
    license: OpaqueID
    rights_verified: bool
    consent: bool
    purpose: Literal["evaluation"]
    source_sha256: Digest

    @model_validator(mode="after")
    def verify_attestation(self):
        if (
            not self.rights_verified
            or not self.consent
            or self.license.lower() in {"unknown", "none", "noassertion", "unlicensed"}
        ):
            raise ValueError("verified evaluation rights required")
        return self


class Strategy(Strict):
    id: OpaqueID
    config_sha256: Digest
    index_build_ms: Duration | None = None
    index_age_seconds: Duration | None = None


class Ranking(Strict):
    ids: list[OpaqueID] = Field(max_length=MAX_RANK)
    latency_ms: Duration | None = None
    context_bytes: int | None = Field(default=None, ge=0, le=10**9)
    cpu_ms: Duration | None = None
    gpu_ms: Duration | None = None
    npu_ms: Duration | None = None


class EvaluationCase(Strict):
    id: OpaqueID
    relevance: dict[OpaqueID, Grade] = Field(min_length=1, max_length=MAX_RANK)
    baseline: Ranking
    candidate: Ranking

    @model_validator(mode="after")
    def positives(self):
        if not any(self.relevance.values()):
            raise ValueError("each case needs a positive judgment")
        return self


class Evaluation(Strict):
    version: int = Field(ge=1, le=1)
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    provenance: Provenance
    baseline: Strategy
    candidate: Strategy
    cases: list[EvaluationCase] = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def matched(self):
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("duplicate case")
        if self.baseline.id == self.candidate.id:
            raise ValueError("distinct strategies required")
        return self


def evaluate(data: Evaluation, k: int) -> dict:
    if type(k) is not int or not 1 <= k <= MAX_RANK:
        raise ValueError("cutoff out of range")
    return {
        "version": 1,
        "revision": data.revision,
        "k": k,
        "cases": len(data.cases),
        "evaluation_digest": hashlib.sha256(
            json.dumps(
                data.model_dump(),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "provenance": data.provenance.model_dump(),
        **compare_rankings(data.cases, data.baseline, data.candidate, k),
    }


def unique_keys(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError("duplicate JSON key")
        result[name] = value
    return result


def read_evaluation(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE:
            raise ValueError("regular bounded evaluation file required")
        raw = source.read(MAX_FILE + 1)
        if len(raw) > MAX_FILE:
            raise ValueError("evaluation file too large")
    return Evaluation.model_validate(json.loads(raw, object_pairs_hook=unique_keys))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local paired evaluation JSON file")
    parser.add_argument("--k", type=int, default=10, help="Ranking cutoff")
    args = parser.parse_args(argv)
    try:
        report = evaluate(read_evaluation(args.input), args.k)
    except (OSError, ValueError, ValidationError, RecursionError):
        parser.exit(
            2, "Evaluation refused. Check provenance, schema, size and cutoff.\n"
        )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

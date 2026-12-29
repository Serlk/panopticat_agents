"""A stricter adaptive rule, evaluated only on the dispatcher's eligible pair."""

import time
from collections import Counter

from . import lab_metrics, supervision, trees

PAIR = {"codex", "kimi"}
ROLES = {"developer", "researcher", "technical_writer", "qa_engineer"}
FLOOR = 0.5
LIMIT = 128
VERSION = trees.digest(
    [
        "eligible-pair-scoped-v2",
        sorted(PAIR),
        sorted(ROLES),
        sorted(supervision.LOW),
        supervision.WINDOW,
        supervision.MINIMUM,
        supervision.RATE,
        "veto-unsupported-promotion-v1",
        lab_metrics.Z_95,
        FLOOR,
    ]
)


def same_scope(t, root, binding, policy):
    return (
        t.get("root") == root
        and t.get("history_binding") == binding
        and t.get("history_policy") == policy
        and (not t.get("shared_scope") or t.get("scope_policy") == policy)
    )


def compare(base, actual, guarded, good, total):
    """Only veto an evidence-based promotion. Never reverse failure avoidance."""
    if base == actual:
        return actual, "UNCHANGED"
    if guarded:
        return actual, "AVOID_FAILURE"
    low, _ = lab_metrics.wilson(good, total)
    if low is not None and low >= FLOOR:
        return actual, "SUPPORTED"
    return base, "LOW_EVIDENCE"


def observe(out, t, candidates, samples, actual, jobs):
    # No provider probes, secondary history reads, task mutations or event writes.
    if len(candidates) != 2 or set(samples) != PAIR or not t.get("history_binding"):
        return
    scope = t.get("root"), t["history_binding"], t.get("history_policy")
    for row in jobs:
        if (
            row.get("project") == t["project"]
            and row.get("owner") in PAIR
            and (row.get("advisory") or row.get("category") == t["category"])
            and not same_scope(row, *scope)
        ):
            return
    base = min(candidates)[1]
    guarded = bool(samples[base].get("concern") or samples[base].get("recent_failure"))
    good, total = (samples[actual].get(k, 0) for k in ("good", "total"))
    alternative, reason = compare(base, actual, guarded, good, total)
    out.update(
        version=VERSION,
        baseline=base,
        actual=actual,
        alternative=alternative,
        guarded=guarded,
        good=good,
        total=total,
        reason=reason,
        category=t["category"],
        role=t.get("role", "developer"),
        kind=t["kind"],
    )


def read(row, pid, scope):
    from . import assignment_history, delivery, lab_replay

    task = lab_replay.payload_json(row["body"])
    data = lab_replay.payload_json(row["sanitized_payload"])
    proof = data["replay"]
    route = proof["route"]
    if not (
        route["version"] == VERSION
        and task["project"] == pid
        and task.get("provider", "auto") == "auto"
        and not task.get("advisory")
        and task["task_id"] == row["task_id"]
        and same_scope(task, *scope)
        and route["category"] == task["category"] in supervision.LOW
        and route["role"] == task.get("role", "developer") in ROLES
        and route["kind"] == task["kind"] in (*supervision.READ, "task")
        and route["actual"]
        == data["provider"]
        == task["attempts"][0]["provider"]
        in PAIR
        and route["baseline"] in PAIR
        and task["attempts"][0]["assignment_event"] == row["event_id"]
        and proof["assignment"] == delivery.assignment(task, 1)
        and assignment_history.bound(row, task, data, 1)
        and row["agent_id"] == route["actual"] + "-" + task["task_id"][:8]
        and proof["attempt"] == 1
        and lab_replay.delivery_event(row, task, route["actual"], data)
    ):
        return
    base, actual, guarded = route["baseline"], route["actual"], route["guarded"]
    good, total = route["good"], route["total"]
    if not (
        type(guarded) is bool
        and type(good) is type(total) is int
        and 0 <= good <= total <= supervision.WINDOW
    ):
        return
    if (
        base != actual
        and not guarded
        and (
            actual != "kimi"
            or total < supervision.MINIMUM
            or good * 100 < supervision.RATE * total
        )
    ):
        return
    alternative, reason = compare(base, actual, guarded, good, total)
    if (alternative, reason) != (route["alternative"], route["reason"]):
        return
    result = None
    attempt = task["attempts"][0]
    if (
        len(task["attempts"]) == 1
        and not task.get("cleaned")
        and delivery.mark(attempt) == "RETURNED"
        and not attempt.get("failed")
        and lab_metrics.timestamp(attempt.get("end"))
        and attempt["end"] >= row["timestamp"]
    ):
        result, _ = lab_metrics.verified_outcome(task, actual)
    return (
        route["category"],
        route["role"],
        route["kind"],
        base,
        actual,
        alternative,
        reason,
        good,
        total,
    ), result


def report(e, pid, namespace):
    from . import lab_periods, shadow_policy

    try:
        registered, *scope = lab_periods.scope(e, pid)
    except (OSError, ValueError, KeyError):
        return None
    if registered != namespace:
        return None
    now = time.time()
    # Restrict the rowid walk *before* joining jobs. Old or unscoped rows
    # never contribute to totals, examples, or data quality counters.
    rows = e.db.execute(
        """
        WITH recent AS MATERIALIZED (
          SELECT event_id, timestamp, agent_id, task_id, source, schema_version,
                 correlation_id, event_type, sanitized_payload
          FROM events NOT INDEXED
          WHERE event_id > (SELECT coalesce(max(event_id),0) FROM events) - ?
          AND timestamp BETWEEN ? AND ? AND project_id=? AND source='worker'
          AND event_type='PROVIDER_ASSIGNED' AND length(cast(sanitized_payload as blob)) <= 4096
          ORDER BY event_id DESC LIMIT ?
        )
        SELECT recent.*, j.body FROM recent JOIN jobs j ON j.id=recent.task_id
        WHERE j.project=? AND length(cast(j.body as blob)) <= 65536
        """,
        (
            shadow_policy.EVENT_TAIL,
            now - shadow_policy.EVENT_DAYS * 86400,
            now,
            pid,
            LIMIT,
            pid,
        ),
    )
    groups = {}
    counts = Counter()
    for row in rows:
        try:
            item = read(row, pid, scope)
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            RecursionError,
            OverflowError,
        ):
            continue
        if not item:
            continue
        key, result = item
        category, role, kind, base, actual, alternative, reason, good, total = key
        group = groups.setdefault(
            key,
            {
                "category": category,
                "role": role,
                "kind": kind,
                "baseline": base,
                "actual": actual,
                "alternative": alternative,
                "reason": reason,
                "good": good,
                "total": total,
                "lower": lab_metrics.wilson(good, total)[0],
                "assignments": 0,
                "judged": 0,
                "accepted": 0,
            },
        )
        group["assignments"] += 1
        group["judged"] += int(result is not None)
        group["accepted"] += int(result is True)
        counts["assignments"] += 1
        counts["overrides"] += int(actual != base)
        counts["differences"] += int(actual != alternative)
    return {
        "version": VERSION,
        "floor": FLOOR,
        "window": supervision.WINDOW,
        "days": shadow_policy.EVENT_DAYS,
        "tail": shadow_policy.EVENT_TAIL,
        "limit": LIMIT,
        "assignments": counts["assignments"],
        "overrides": counts["overrides"],
        "differences": counts["differences"],
        "groups": [
            groups[key] for key in sorted(groups, key=lambda x: (x[4] == x[5], x))
        ],
    }

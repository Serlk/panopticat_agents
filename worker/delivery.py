"""Orchestrator evidence for one assignment. Never infer billing or approval."""

import re
from collections import Counter

from . import kimi_diagnostic

MARKS = frozenset(
    {
        "PREPARED",
        "MAY_HAVE_SENT",
        "RECEIVED",
        "RETURNED",
        "REFUSED",
        "ERROR",
        "UNKNOWN",
    }
)


def mark(attempt):
    if "delivery" not in attempt:
        return "UNRECORDED"
    value = attempt["delivery"]
    return value if isinstance(value, str) and value in MARKS else "UNKNOWN"


def ambiguous(task):
    last = (task.get("attempts") or [{}])[-1]
    state = mark(last)
    return (
        task.get("reason") == "uncertain"
        or state == "UNKNOWN"
        or (state == "MAY_HAVE_SENT" and task.get("status") != "RUNNING")
    )


def status(task):
    attempts = task.get("attempts")
    return {
        "delivery": mark(attempts[-1]) if attempts else None,
        "replay_blocked": ambiguous(task),
        **(kimi_diagnostic.fields(attempts[-1]) if attempts else {}),
    }


def history(attempt):
    return {
        **{k: attempt[k] for k in ("at", "end", "provider", "reason") if k in attempt},
        "delivery": mark(attempt),
        **kimi_diagnostic.fields(attempt),
    }


def counts(attempts):
    return dict(Counter(map(mark, attempts)))


def record(row, attempt, n=1):
    bucket = row.setdefault("delivery_counts", {})
    key = mark(attempt)
    bucket[key] = bucket.get(key, 0) + n


def assignment(task, number):
    """Bind the event to the original immutable assignment, never its outcome."""
    from . import trees

    a = task["attempts"][number - 1]
    return trees.digest(
        [
            "assignment-v1",
            task["project"],
            task["task_id"],
            task.get("repository_id"),
            task.get("history_binding"),
            task.get("history_policy"),
            number,
            a["provider"],
            a["at"],
            a.get("assigned_base"),
            a.get("assigned_model"),
            a.get("profile_version"),
        ]
    )


def evidence(task, state):
    """Fixed fields only. An attempt can outlive its ownership of the task."""
    attempts = task["attempts"]
    a = attempts[-1]
    return {
        "schema": 1,
        "attempt": len(attempts),
        "assigned_at": a["at"],
        "provider": a["provider"],
        "delivery": state,
        "binding": task.get("history_binding"),
        "policy": task.get("history_policy"),
    }


def dispatch_prefix(task_id, attempt):
    return f"{task_id}:dispatch:{attempt}:"


def publish(store, task, kind, details, *, at=None):
    provider = details["provider"]
    if not isinstance(provider, str) or not re.fullmatch(
        r"[a-z][a-z0-9_-]{0,31}", provider
    ):
        return
    key = task["task_id"]
    store.emit(
        kind,
        task,
        agent=provider + "-" + key[:8],
        at=at,
        source="worker",
        payload={"replay": details},
        key=dispatch_prefix(key, details["attempt"])
        + f"{kind}:{details['delivery']}:{int(details.get('replay_blocked', False))}",
    )


def reply(store, task, at):
    # This proves the local adapter returned. It grants no right to retry and
    # does not mark a result saved, reviewed, or successful.
    publish(
        store, task, "LAB_ADAPTER_REPLY", evidence(task, "RECEIVED") | {"reply_at": at}
    )


def transition(store, task, old):
    attempts = task.get("attempts") or []
    prior = (old or {}).get("attempts") or []
    # Assignment is already captured by PROVIDER_ASSIGNED. Never backfill
    # historical marks on import, cleanup, review, or ordinary re-save.
    if not attempts or len(attempts) != len(prior):
        return
    a, b = attempts[-1], prior[-1]
    if (
        not isinstance(a, dict)
        or not isinstance(b, dict)
        or not a.get("at")
        or a.get("provider") != b.get("provider")
        or a.get("at") != b.get("at")
        or not isinstance(a.get("delivery"), str)
        or a["delivery"] not in MARKS
    ):
        return
    state = a["delivery"]
    blocked = ambiguous(task)
    if state == b.get("delivery") and (
        state != "MAY_HAVE_SENT" or blocked == ambiguous(old)
    ):
        return
    # move() timestamps the lifecycle change before save(). Keep evidence
    # published in that same transaction at its first terminal/waiting step.
    # Its smaller event id includes it in an as-of view of that step.
    at = next(
        (
            stamp
            for stamp, step, _ in task.get("history", [])[len(old.get("history", [])) :]
            if step
            in {
                "COMPLETED",
                "CANCELLED",
                "FAILED",
                "WAITING_FOR_PROVIDER",
                "REVIEW_PENDING",
            }
        ),
        None,
    )
    publish(
        store,
        task,
        "LAB_PROVIDER_DELIVERY",
        evidence(task, state) | {"replay_blocked": blocked} | kimi_diagnostic.fields(a),
        at=at,
    )

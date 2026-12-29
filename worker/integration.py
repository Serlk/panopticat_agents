"""Bind a forward Git intent to the existing test, review and event ledger."""

import json

from . import experience, routing, task_outputs, trees
from .admin import identity
from .policy import require


def event(e, t, kind, *, index=None, event_id=None):
    if index is None:
        row = e.db.execute(
            "SELECT * FROM events WHERE event_id=?", (event_id,)
        ).fetchone()
    else:
        key = f"{t['task_id']}:{index}"
        row = e.db.execute("SELECT * FROM events WHERE dedupe=?", (key,)).fetchone()
    require(
        row
        and row["task_id"] == row["correlation_id"] == t["task_id"]
        and row["project_id"] == t["project"]
        and row["source"] == "worker"
        and row["schema_version"] == 1
        and row["event_type"] == kind,
        "integration event mismatch",
    )
    return row, json.loads(row["sanitized_payload"])


class ConfirmationRequired(ValueError):
    """The review remains valid while the owner decides."""


def evidence(e, t, *, historical=False):
    try:
        return _evidence(e, t, historical=historical)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("review evidence mismatch") from exc


def _evidence(e, t, *, historical):
    """No model call. A spent quota cannot revoke an already recorded review."""
    p = e.task_project(t)
    guard = routing.gate(e, t)
    rev = t["result_revision"]
    require(
        t["phase"] == t["kind"] == "task"
        and not t.get("script_name")
        and not t.get("omitted")
        and not t.get("commit")
        and not t.get("rollback")
        and not t.get("pending_rollback")
        and not e.archived(t["project"])
        and t.get("history_binding") == identity(p.root)
        and t.get("history_policy") == trees.digest(sorted(p.exclude))
        and guard == t.get("tested_policy") == t.get("approved_policy")
        and p.test
        and t["tests"]
        and rev != t["base_hash"],
        "review policy changed",
    )
    decision = t["decision"]
    last = t["tests"][-1]
    pos = len(t["history"]) - (2 if historical else 1)
    stamp, state, _ = t["history"][pos]
    require(
        pos >= 0
        and state == "APPROVED"
        and last["command"] == p.test
        and last["revision"] == rev
        and experience.review_proven(t, experience.test_evidence(t, stamp), stamp)
        and decision["test_at"] == last["at"]
        and type(last["exit"]) is int
        and last["exit"] == 0,
        "review evidence mismatch",
    )
    if historical:
        e.providers.check_review_policy(t, decision["reviewer"])
    else:
        e.providers.check_reviewer(t, decision["reviewer"])
    receipt, _, approval = review_events(e, t, pos)
    require(
        not e.db.execute(
            "SELECT 1 FROM events WHERE dedupe=?", (f"{t['task_id']}:{pos + 2}",)
        ).fetchone(),
        "integration event collision",
    )
    if guard["confirm"] and t.get("confirmed") != rev:
        raise ConfirmationRequired("local user confirmation required")
    return review_fingerprint(t, guard, receipt, approval["event_id"])


def review_events(e, t, pos):
    """Check the stored test and approval without granting authority to apply."""
    receipt = task_outputs.linked_record(t, command=False, number=len(t["tests"]))
    return check_review_events(e, t, pos, receipt)


def check_review_events(e, t, pos, receipt):
    """Check ledger rows against an already verified independent test receipt."""
    decision = t["decision"]
    last = t["tests"][-1]
    rev = t["result_revision"]
    stamp = t["history"][pos][0]
    number = len(t["tests"])
    test, test_data = event(e, t, "TEST_COMPLETED", event_id=receipt["event_id"])
    approval, data = event(e, t, "REVIEW_APPROVED", index=pos)
    require(
        receipt["source"] == "independent_test"
        and receipt["base_revision"] == t["base_revision"]
        and receipt["revision"] == receipt["before"] == rev
        and test["event_id"] < approval["event_id"]
        and test["timestamp"] == last["at"]
        and test_data["exit"] == 0
        and test_data["replay"] == {"digest": rev, "check": number}
        and approval["timestamp"] == stamp
        and data["replay"]
        == {
            "digest": rev,
            "base_revision": t["base_revision"],
            "reviewer": decision["reviewer"],
            "check": number,
            "test_at": last["at"],
            "test_event": test["event_id"],
            "authors": decision["authors"],
        },
        "test or approval event changed",
    )
    return receipt, test, approval


def review_fingerprint(t, guard, receipt, approval_id):
    return trees.digest(
        [
            "integration-v1",
            t["project"],
            t["history_binding"],
            t["history_policy"],
            t["task_id"],
            t["paths"],
            t["base_hash"],
            t["owner"],
            t["decision"],
            guard,
            t.get("confirmed"),
            task_outputs.reference(t, receipt),
            approval_id,
        ]
    )


def verify_intent(e, t):
    proof = evidence(e, t, historical=True)
    oid = t["pending_commit"]
    stamp, state, _ = t["history"][-1]
    row, data = event(e, t, "INTEGRATION_STARTED", index=len(t["history"]) - 1)
    require(
        state == "APPLYING"
        and experience.revision(oid)
        and row["timestamp"] == stamp
        and data["replay"]["intent"] == t["apply_intent"] == trees.digest([proof, oid]),
        "invalid integration intent",
    )

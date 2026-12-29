"""Historical executor metadata only. Never resolve a task for live access here."""

import json

from . import delivery, history_registration, lab_replay, skill_evidence, trees
from . import experience as ex
from .store import SUMMARY_BODY

KINDS = frozenset(
    {
        "PROVIDER_ASSIGNED",
        "FALLBACK_ACTIVATED",
        "TOOL_COMPLETED",
        "LAB_PROVIDER_DELIVERY",
        "LAB_ADAPTER_REPLY",
    }
)
FIELDS = frozenset(
    {
        "task_id",
        "provider",
        "previous_provider",
        "attempt",
        "profile_version",
        "assigned_model",
        "base_revision",
        "delivery",
        "assigned_at",
        "reply_at",
        "replay_blocked",
    }
)


def during(attempts, n, at):
    if (
        type(n) is not int
        or not isinstance(attempts, list)
        or not 1 <= n <= len(attempts)
    ):
        return False
    current = attempts[n - 1]
    if (
        not isinstance(current, dict)
        or not ex.recorded_at(current.get("at"))
        or current["at"] > at
    ):
        return False
    end = current.get("end")
    if end is not None and (not ex.recorded_at(end) or at > end):
        return False
    if n < len(attempts):
        later = attempts[n]
        if (
            not isinstance(later, dict)
            or not ex.recorded_at(later.get("at"))
            or at >= later["at"]
        ):
            return False
    return True


def bound(row, t, data, n):
    if (
        not {"schema_version", "correlation_id"}.issubset(row.keys())
        or row["source"] != "worker"
        or row["schema_version"] != 1
        or row["task_id"] != row["correlation_id"]
    ):
        return False
    attempts = t.get("attempts")
    if not during(attempts, n, row["timestamp"]):
        return False
    attempt = attempts[n - 1]
    event_id = attempt.get("assignment_event")
    proof = data.get("replay", {})
    if not isinstance(proof, dict):
        return False
    # Legacy attempts predate the independent assignment fingerprint.
    if "assignment_event" not in attempt and "assignment" not in proof:
        return True
    if type(event_id) is not int or event_id <= 0:
        return False
    if attempt["provider"] in ("codex", "kimi") and proof.get(
        "assignment"
    ) != delivery.assignment(t, n):
        return False
    if row["event_type"] == "PROVIDER_ASSIGNED":
        return event_id == row["event_id"]
    if row["event_type"] == "FALLBACK_ACTIVATED":
        return event_id == row["event_id"] + 1
    return event_id < row["event_id"]


def read_skill(row, t, data, item, name):
    n = item.get("attempt")
    if not (
        n
        and ex.revision(data.get("revision"))
        and data["revision"] == item.get("base_revision")
        and "profile_version" in item
        and bound(row, t, data, n)
    ):
        return False
    a = t["attempts"][n - 1]
    evidence = skill_evidence.observed(t, n, a)
    if not evidence or name not in evidence[2]:
        return False
    selected, _, _, stamp = evidence
    proof = data.get("replay", {})
    if ("assignment_event" in a or "skill_digest" in proof) and (
        not stamp or proof.get("skill_digest") != selected[name]
    ):
        return False
    item.pop("digest", None)
    item["skill"] = name
    if stamp:
        item["digest"] = selected[name]
    return True


def handoff(row, t, data, owner):
    attempts = t.get("attempts")
    if not isinstance(attempts, list):
        return None
    previous = data.get("from")
    if not previous or previous == owner or data.get("to") != owner:
        return None
    proof = data.get("replay", {})
    if not isinstance(proof, dict):
        return None
    candidates = (
        [proof["attempt"]] if "attempt" in proof else range(2, len(attempts) + 1)
    )
    for n in candidates:
        if (
            type(n) is int
            and n >= 2
            and bound(row, t, data, n)
            and isinstance(attempts[n - 2], dict)
            and attempts[n - 2].get("provider") == previous
            and attempts[n - 1]["provider"] == owner
            and ex.recorded_at(attempts[n - 2].get("end"))
            and attempts[n - 2]["end"] <= attempts[n - 1]["at"]
        ):
            return n
    return None


def metadata(row, t):
    kind = row["event_type"]
    data = lab_replay.payload_json(row["sanitized_payload"])
    if kind == "TOOL_COMPLETED" and data.get("tool") != "workspace.read_skill":
        return None
    fields = lab_replay.task_event(row, t, True, lab=True)
    if not fields or not fields.get("provider"):
        return None
    if kind == "PROVIDER_ASSIGNED" and fields.get("delivery") != "PREPARED":
        return None
    if kind == "FALLBACK_ACTIVATED" and "previous_provider" not in fields:
        return None
    if "attempt" not in fields:
        return None
    item = {k: fields[k] for k in FIELDS if k in fields}
    if kind == "TOOL_COMPLETED":
        item["skill"] = fields["skill"]
        if "digest" in fields:
            item["digest"] = fields["digest"]
    return dict(
        item, id=row["event_id"], event=kind, at=row["timestamp"], source="worker"
    )


def renamed(e, pid, rows, current, state, observed, high):
    """Match only the IDs in this bounded history window, never an old project grant."""
    latest = state["renamed_at"]
    repository = observed["repository"]
    git = state["git"]
    if not (
        latest <= high
        and state["project"]
        and git
        and git.repo.common == state["root"] / ".git"
        and repository
        and state["binding"]
    ):
        return {}
    candidates = [
        r
        for r in rows
        if r["event_type"] in KINDS
        and r["event_id"] < latest
        and r["task_id"] not in current
        and ex.matching(r["task_id"], ex.TASK_ID)
        and r["schema_version"] == 1
        and r["source"] == "worker"
        and r["task_id"] == r["correlation_id"]
    ]
    if not candidates:
        return {}
    try:
        if history_registration.registration(e, pid, latest, high) != [latest, latest]:
            return {}
    except ValueError:
        return {}
    # Cache a registration interval across adjacent rows in the same window.
    matched = {}
    until = 0
    for row in sorted(candidates, key=lambda r: r["event_id"]):
        if row["event_id"] >= until:
            try:
                original, until = history_registration.boundary(e, pid, row["event_id"])
            except ValueError:
                return {}
        if not until or until > latest:
            return {}
        if original != pid:
            matched.setdefault((row["task_id"], original), []).append(row)
    if not matched:
        return {}
    policy = trees.digest(sorted(state["project"].exclude))
    result = {}
    for key, original, body in e.db.execute(
        f"""SELECT jobs.id,jobs.project,{SUMMARY_BODY}
        FROM json_each(?) AS x CROSS JOIN jobs
        WHERE jobs.id=json_extract(x.value,'$[0]') AND jobs.project=json_extract(x.value,'$[1]')""",
        (json.dumps(list(matched)),),
    ):
        events = matched.get((key, original))
        if not events:
            continue
        try:
            t = json.loads(body)
            if not (
                ex.belongs(t, key, original, state, observed)
                and t.get("repository_id") == repository
                and t.get("history_binding") == state["binding"]
                and t.get("history_policy") == policy
                # Retention erases content, not the attempt ledger. Only
                # metadata() can project these rows, never output or restore.
                and not (t.get("read_pin") or t.get("provider") == "strata")
                and (
                    not t.get("shared_scope")
                    or t.get("scope_policy") == policy
                    and t.get("paths")
                )
            ):
                continue
            for row in events:
                if row["timestamp"] >= t["created"] and (item := metadata(row, t)):
                    result[row["event_id"]] = item
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            RecursionError,
        ):
            continue
    return result

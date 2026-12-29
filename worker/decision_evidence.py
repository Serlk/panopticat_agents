"""Read-only evidence for a specific Git document change, never an approval."""

import json
from itertools import pairwise

from . import experience as ex
from . import (
    git_center,
    integration,
    lab_metrics,
    lab_replay,
    task_outputs,
    trees,
)
from .history_registration import boundary, registration
from .policy import require

LOOKUP = """SELECT event_id, task_id FROM events WHERE project_id=?
    AND source='worker' AND event_type='INTEGRATION_COMPLETED'
    AND CASE WHEN json_valid(sanitized_payload) THEN json_extract(sanitized_payload,'$.replay.revision') END=?
    AND event_id<? LIMIT 2"""


def candidate(e, pid, state):
    # The publication is itself bounded by this side's cursor and watermark.
    # An event appended later cannot create or obscure the historical link.
    publication = ex.profile_publication(e, pid, state["cutoff"], state["replay"])
    if not publication:
        return None
    commit = state["profile"].verified_revision
    rows = e.db.execute(LOOKUP, (pid, commit, publication[3])).fetchall()
    if len(rows) == 1 and ex.matching(rows[0]["task_id"], ex.TASK_ID):
        return rows[0], publication[0]


def changed_parents(git, path, commits):
    """A sole parent and a content change at the literal path, including additions."""
    result = {}
    for commit in commits:
        try:
            headers = git.git("cat-file", "commit", commit, limit=16384).split(
                b"\n\n", 1
            )[0]
            (parent,) = [
                line[7:].decode("ascii")
                for line in headers.splitlines()
                if line.startswith(b"parent ")
            ]
            if not ex.revision(parent):
                continue
            raw = git.git(
                "--literal-pathspecs",
                "diff-tree",
                "--no-commit-id",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "-r",
                "--raw",
                "--no-abbrev",
                "-z",
                parent,
                commit,
                "--",
                path,
                limit=4096,
            )
            info, name, end = raw.split(b"\0")
            old_mode, mode, old, new, status = info.decode("ascii").split()
            if (
                not end
                and name == path.encode()
                and status in ("A", "M")
                and old_mode in (":000000", ":100644", ":100755")
                and mode in ("100644", "100755")
                and ex.revision(old)
                and ex.revision(new)
                and old != new
            ):
                result[commit] = parent
        except (ValueError, OSError):
            # A missing parent or a mode-only change does not prevent comparison.
            continue
    return result


def link(e, pid, state, path, parent):
    try:
        result = evidence(e, pid, state, path, parent)
        if not result:
            return None
        proof, _, rename = result
        if rename:
            # One short-lived reference only for this check, never a project
            # alias accepted by the live task, command, apply or replay APIs.
            cursor = lab_replay.cursor_for(
                {
                    "position": state["replay"],
                    "rename": rename,
                    "proof": trees.digest(proof),
                    "event": proof["output"]["event"],
                }
            )
            proof["output"]["ref"] = "adr1." + cursor
        return proof
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        # Legacy or incomplete evidence is not an entitlement to a positive label.
        return None


def evidence(e, pid, state, path, parent):
    commit = state["profile"].verified_revision
    hit = candidate(e, pid, state)
    if not hit:
        return None
    row, published = hit
    key = row["task_id"]
    repo = state["git"].repo
    repository = git_center.identify(repo.common)
    policy = trees.digest(sorted(state["project"].exclude))
    original, rename = boundary(e, pid, row["event_id"])
    record = e.db.execute(
        "SELECT body FROM jobs WHERE project=? AND id=?", (original, key)
    ).fetchone()
    if not record:
        return None
    t = json.loads(record[0])
    # The receipt and intent remain sealed to the immutable task. The
    # ledger and the operator's current authority use today's registration.
    ledger = t | {"project": pid}
    guard = t["approved_policy"]
    require(
        repo.common == state["root"] / ".git"
        and ex.belongs(t, key, original, state, {"repository": repository})
        and (not rename or e.task_project(ledger) == state["project"])
        and t.get("repository_id") == repository
        and t.get("history_binding") == state["binding"]
        and (t.get("output_binding") or t["history_binding"]) == state["binding"]
        and t.get("history_policy") == policy
        and (
            not t.get("shared_scope")
            or (t.get("scope_policy") == policy and t["paths"])
        )
        and (
            not t["paths"]
            or any(path == p or path.startswith(p + "/") for p in t["paths"])
        )
        and not t.get("cleaned")
        and not t.get("pending_rollback")
        and not t.get("script_name")
        and not t.get("omitted")
        and t["kind"] == t["phase"] == "task"
        and t["commit"] == t["pending_commit"] == commit
        and t["base_revision"] == parent
        and lab_metrics.verified_integration(t)
        and guard == t["tested_policy"]
        and guard["test"]
        and guard["test"] == t["tests"][-1]["command"]
        and (not guard["confirm"] or t.get("confirmed") == t["result_revision"]),
        "unbound application",
    )
    pos = len(t["history"]) - 3
    require(
        pos >= 0
        and [step[1] for step in t["history"][pos:]]
        == ["APPROVED", "APPLYING", "APPLIED"],
        "wrong history",
    )
    approved = t["history"][pos][0]
    require(
        ex.review_proven(t, ex.test_evidence(t, approved), approved),
        "review unavailable",
    )
    receipt = task_outputs.linked_record(t, command=False, number=len(t["tests"]))
    _, test, approval = integration.check_review_events(e, ledger, pos, receipt)
    started, intent = integration.event(e, ledger, "INTEGRATION_STARTED", index=pos + 1)
    applied, done = integration.event(e, ledger, "INTEGRATION_COMPLETED", index=pos + 2)
    proof = integration.review_fingerprint(t, guard, receipt, approval["event_id"])
    chain = (test, approval, started, applied)
    require(
        applied["event_id"] == row["event_id"]
        and boundary(e, pid, test["event_id"]) == (original, rename)
        and started["timestamp"] == t["history"][pos + 1][0]
        and applied["timestamp"] == t["history"][pos + 2][0]
        and intent["replay"]["intent"] == trees.digest([proof, commit])
        and done["replay"]
        == {"base_revision": parent, "revision": commit, "digest": t["result_revision"]}
        and all(ex.recorded_at(r["timestamp"]) for r in chain)
        and all(
            a["event_id"] < b["event_id"] and a["timestamp"] <= b["timestamp"]
            for a, b in pairwise(chain)
        )
        and applied["timestamp"] <= published
        and t["created"] <= test["timestamp"] <= t["decision"]["at"] <= approved,
        "unproven timeline",
    )
    output = lab_replay.output_link(
        test,
        t,
        lab_replay.payload_json(test["sanitized_payload"]),
        {"digest": t["result_revision"]},
    )
    require(output["status"] == "LINKED", "no check link")
    return (
        {
            "task_id": key,
            "result_digest": t["result_revision"],
            "reviewer": t["decision"]["reviewer"],
            "test_at": test["timestamp"],
            "reviewed_at": t["decision"]["at"],
            "integrated_at": applied["timestamp"],
            "review_event": approval["event_id"],
            "integration_event": applied["event_id"],
            "output": output,
        },
        t,
        registration(e, pid, rename, state["replay"]["high"][1]) if rename else None,
    )

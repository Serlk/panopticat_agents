"""Bounded read-only projections over the existing project evidence and event ledger."""

import hashlib
import json
import re
import time
from contextlib import closing
from pathlib import PurePosixPath

from . import (
    file_view,
    git_safe,
    history_registration,
    lab_metrics,
    profiles,
    registry,
    supervision,
    trees,
)
from .admin import identity
from .policy import require
from .store import SUMMARY_BODY, Store

TASK_ID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")
SOURCE_ID = re.compile(r"[a-z][a-z0-9_-]{0,31}")
MAX_ENTRIES = 80
MAX_TASKS = 160
ERRORS = (ValueError, KeyError, OSError, RuntimeError, TypeError)
TASK_EVENTS = (
    "TASK_CREATED",
    "TASK_QUEUED",
    "WAITING_FOR_PROVIDER",
    "PROVIDER_ASSIGNED",
    "LAB_PROVIDER_DELIVERY",
    "LAB_ADAPTER_REPLY",
    "TOOL_COMPLETED",
    "INTEGRATION_STARTED",
    "INTEGRATION_ROLLED_BACK",
    "TASK_STARTED",
    "TASK_COMPLETED",
    "TASK_FAILED",
    "TASK_CANCELLED",
    "FALLBACK_ACTIVATED",
    "REVIEW_REQUESTED",
    "REVIEW_APPROVED",
    "REVIEW_REJECTED",
    "REVIEW_INVALIDATED",
    "CHANGES_REQUESTED",
    "OPERATOR_ACKNOWLEDGED",
    "OPERATOR_RATING",
    "ANALYSIS_RATED",
    "PROPOSAL_ACCEPTED",
    "TEST_COMPLETED",
    "INTEGRATION_COMPLETED",
)


def matching(value, pattern):
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def recorded_at(value):
    return value if lab_metrics.timestamp(value) else None


def revision(value):
    return matching(value, git_safe.HASH)


def digest(value):
    return matching(value, DIGEST)


def freshness(current, evidence_revision):
    if not current or not evidence_revision:
        return "UNKNOWN"
    return "CURRENT" if current == evidence_revision else "STALE"


def prior_publication(e, pid, profile, publication, expected):
    """Match the original audit tag after registry.migrate rewrote project_id."""
    from . import lab_replay

    # Only the first rename after publication identifies the then-active ID.
    # Older installs retain the initial registration key but no rename events.
    names = set()
    for kind, condition, order in (
        ("PROJECT_RENAMED", ">", "ASC"),
        ("PROJECT_REGISTERED", "<", "DESC"),
    ):
        row = e.db.execute(
            f"""SELECT dedupe,sanitized_payload FROM events
            WHERE project_id=? AND event_id {condition} ? AND source='worker'
            AND event_type IN ('PROJECT_REGISTERED','PROJECT_RENAMED')
            AND task_id IS NULL AND event_type=?
            ORDER BY event_id {order} LIMIT 1""",
            (pid, publication, kind),
        ).fetchone()
        if not row:
            continue
        if kind == "PROJECT_REGISTERED":
            if isinstance(row[0], str) and row[0].startswith("project:"):
                names.add(row[0].removeprefix("project:"))
        else:
            mark = lab_replay.payload_json(row[1]).get("replay")
            if isinstance(mark, dict) and isinstance(mark.get("previous"), str):
                names.add(mark["previous"])
    return any(
        old != pid
        and profiles.tag(profiles.dump(profile.model_copy(update={"project_id": old})))
        == expected
        for old in names
    )


def profile_publication(e, pid, cutoff, replay):
    from . import lab_replay

    return e.db.execute(
        """SELECT timestamp,source,sanitized_payload,event_id FROM events
        WHERE project_id=? AND event_type='PROFILE_UPDATED' AND task_id IS NULL
        AND (timestamp,event_id)<=(?,?) AND event_id<=?
        ORDER BY timestamp DESC,event_id DESC LIMIT 1""",
        (
            pid,
            cutoff,
            replay.get("tie_limit", lab_replay.MAX_KEY),
            replay["high"][1] if replay else lab_replay.MAX_KEY,
        ),
    ).fetchone()


def profile_at(e, pid, cutoff, replay=None):
    if replay is not None:
        # The profile row and its publication have distinct clocks. Apply the
        # exact same tie boundary and insertion watermark as the event list.
        from . import lab_replay

        event = profile_publication(e, pid, cutoff, replay)
        if event:
            evidence = lab_replay.payload_json(event[2])
            v = evidence.get("version")
            if type(v) is int and 0 < v <= lab_replay.MAX_KEY and recorded_at(event[0]):
                row = e.db.execute(
                    """SELECT body FROM profiles WHERE project=? AND version=?
                    AND actor=? AND at<=?""",
                    (pid, v, event[1], event[0]),
                ).fetchone()
                if row:
                    profile = profiles.parse(row[0], pid)
                    expected = evidence.get("digest")
                    if expected == profiles.tag(row[0]):
                        return v, profile, event[0]
                    if prior_publication(e, pid, profile, event[3], expected):
                        return v, profile, event[0]
        return 0, None, None

    row = e.db.execute(
        """SELECT version,body,at FROM profiles WHERE project=? AND at<=?
        ORDER BY version DESC LIMIT 1""",
        (pid, cutoff),
    ).fetchone()
    if row:
        return row[0], profiles.parse(row[1], pid), recorded_at(row[2])
    return 0, None, None


def request(e, pid, before, limit, replay=None):
    require(type(limit) is int and 1 <= limit <= MAX_ENTRIES, "invalid limit")
    now = time.time()
    cutoff = now if before is None else before
    require(recorded_at(cutoff) and cutoff <= now, "invalid cutoff")
    root = registry.verify(e, pid)
    require(not e.archived(pid), "inactive project")
    # Discovery alone may show opaque event history. Only an authorized Git
    # source can expose paths from the profile or recorded inspection.
    try:
        project, git = file_view.project_git(e, pid)
    except ERRORS:
        project, git = None, None
    version, profile, profile_time = profile_at(e, pid, cutoff, replay)
    current_paths = None
    if replay is not None:
        policy_version, active = profiles.stored(e, pid)
        current_paths = frozenset(active.knowledge)
    elif before is None:
        policy_version = version
    else:
        policy_version = profiles.stored(e, pid)[0]
    return {
        "root": root,
        "binding": identity(root) if (root / ".git").exists() else None,
        "project": project.model_copy(deep=True) if project else None,
        "git": git,
        "version": version,
        "policy_version": policy_version,
        "current_paths": current_paths,
        "replay": replay,
        "renamed_at": history_registration.latest(e, pid)
        if replay is not None
        else None,
        "profile": profile,
        "profile_time": profile_time,
        "cutoff": cutoff,
        "limit": limit,
    }


def allowed_path(path, root, project, pid):
    return bool(
        project
        and isinstance(path, str)
        and file_view.permitted(
            path,
            project.exclude,
            pid == "vehicledemo" or root.name.casefold() == "vehicledemo",
        )
    )


def read_git(state, pid):
    git = state["git"]
    observed = {"current": None, "docs": {}, "branch": None, "repository": None}
    if not git:
        return observed
    try:
        repo = git.repo
        observed["repository"] = hashlib.sha256(str(repo.common).encode()).hexdigest()[
            :24
        ]
        current = revision(
            git.git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
        )
        ref = git_safe.read(repo.directory / "HEAD", 1024).strip()
        if ref.startswith(b"ref: refs/heads/"):
            observed["branch"] = ref[5:].decode("utf-8")
        elif current and ref == current.encode():
            observed["branch"] = "HEAD"
        observed["current"] = current
        profile = state["profile"]
        if not current or not profile or not profile.knowledge:
            return observed
        paths = {
            path
            for path in profile.knowledge
            if (state.get("current_paths") is None or path in state["current_paths"])
            and allowed_path(path, state["root"], state["project"], pid)
        }
        document_revision = profile.verified_revision or current
        if not paths or (state["historical"] and not profile.verified_revision):
            return observed
        from . import decision_history

        candidates = {
            path
            for path in paths
            if state.get("replay") is not None
            and profile.verified_revision
            and decision_history.candidate(path)
        }
        blobs = {}
        raw = git.git(
            "--literal-pathspecs",
            "ls-tree",
            "-zl" if candidates else "-z",
            "--full-tree",
            document_revision,
            "--",
            *sorted(paths),
            limit=32768,
        )
        for record in raw.split(b"\0"):
            if not record:
                continue
            meta, label = record.split(b"\t", 1)
            mode, kind, oid, *sizes = meta.decode("ascii").split()
            path = label.decode("utf-8")
            if (
                mode in {"100644", "100755"}
                and kind == "blob"
                and path in paths
                and revision(oid)
            ):
                observed["docs"][path] = oid
                if path in candidates and len(sizes) == 1 and sizes[0].isdigit():
                    blobs[oid] = int(sizes[0])
        if candidates:
            try:
                refs = decision_history.inspect(git, document_revision, blobs)
            except ERRORS:
                refs = {}
            observed["decisions"] = [
                {
                    "path": path,
                    "revision": document_revision,
                    "profile_version": state["version"],
                    "digest": oid,
                    "freshness": freshness(current, document_revision),
                    "preview": state["version"] == state["policy_version"]
                    and current == document_revision,
                    **refs.get(oid, {"status": "UNAVAILABLE"}),
                }
                for path, oid in observed["docs"].items()
                if path in candidates
            ]
    except ERRORS:
        # HEAD and the documents can fail independently, for example after
        # pruning a historical commit. Keep only facts already checked.
        observed["docs"] = {}
    return observed


def provider(value):
    return matching(value, SOURCE_ID)


def entry(pid, key, kind, status, source, at, tip, git_revision, **fields):
    return {
        "id": key,
        "type": kind,
        "status": status,
        "source": source,
        "at": at,
        "project": pid,
        "revision": git_revision,
        "freshness": freshness(tip, git_revision),
        **fields,
    }


def test_evidence(task, before):
    result = digest(task.get("result_revision"))
    matches = [
        {"revision": result, "at": test["at"], "exit": test["exit"]}
        for test in task.get("tests", [])
        if result
        and test.get("revision") == result
        and recorded_at(test.get("at"))
        and test["at"] <= before
        and type(test.get("exit")) is int
    ]
    return matches[-5:]


def review_proven(task, checks, before):
    # This projection mirrors the durable checks used by accepted outcome
    # metrics. It does not interpret review rationale or progress output.
    decision = task.get("decision") or {}
    authors = sorted(set(task.get("authors") or []))
    result = digest(task.get("result_revision"))
    verified_at = recorded_at(decision.get("at"))
    last = checks[-1] if checks else None
    return bool(
        authors
        and provider(decision.get("reviewer"))
        and decision["reviewer"] not in authors
        and decision["reviewer"] != task.get("owner")
        and verified_at
        and verified_at <= before
        and result
        and result
        == task.get("approval")
        == task.get("tested")
        == task.get("reviewed")
        == decision.get("result")
        and decision.get("task") == task["task_id"]
        and decision.get("authors") == authors
        and decision.get("branch") == task.get("branch")
        and decision.get("repository") == task.get("repository_id")
        and decision.get("base") == task.get("base_revision")
        and last
        and last["exit"] == 0
        and decision.get("test_at") == last["at"] <= verified_at
    )


def decision_time(task, state, before):
    for timestamp, status, _ in reversed(task.get("history", [])):
        if status == state and recorded_at(timestamp) and timestamp <= before:
            return timestamp
    return None


def analysis_record(task, jobs, before):
    if not supervision.assessable(task):
        return None
    record = supervision.record(task)
    if type(record.get("value")) is not int or record["value"] not in (-1, 1):
        return None
    if not recorded_at(record.get("at")) or record["at"] > before:
        return None
    if "task" not in record:
        return "OPERATOR_RATING", record
    review = jobs.get(record["task"])
    if not review:
        # Do not recreate evidence from a rating whose underlying review was
        # excluded from this bounded scan.
        return None
    link = review.get("advisory") or {}
    attempt = review.get("attempts", [])
    if not (
        review.get("status") == "COMPLETED"
        and review.get("provider") == review.get("owner") == "codex"
        and review.get("role") == "code_reviewer"
        and not review.get("cleaned")
        and review.get("analysis_verdict") == record["value"]
        and len(attempt) == 1
        and attempt[0].get("provider") == "codex"
        and attempt[0].get("failed") is False
        and attempt[0].get("end") == record["at"]
        and set(attempt[0].get("inspection", {}).get("files_read", {}))
        == set(task.get("paths", []))
        and review.get("base_revision") == link.get("base") == task.get("base_revision")
        and review.get("branch") == link.get("branch") == task.get("branch")
        and review.get("paths") == task.get("paths")
        and link.get("digest") == task.get("result_revision")
        and link.get("source") == task["task_id"]
        and link.get("analysis") == record["stamp"]
    ):
        return None
    return "ANALYSIS_RATED", record


def reviewed_files(task, state, pid, expected=None):
    if not task.get("static_read") or not task.get("attempts"):
        return []
    attempt = task["attempts"][-1]
    if attempt.get("failed") is not False:
        return []
    read = attempt.get("inspection", {}).get("files_read", {})
    if not read or set(read) != set(task.get("paths", [])):
        return []
    return [
        {"path": path, "digest": oid, "algorithm": "sha256"}
        for path, oid in sorted(read.items())[:8]
        if digest(oid)
        and allowed_path(path, state["root"], state["project"], pid)
        and (expected is None or expected.get(path) == oid)
    ]


def task_entries(tasks, state, observed, pid):
    tip, before = observed["current"], state["cutoff"]
    for task in tasks.values():
        key = task["task_id"]
        status = task["status"]
        base = revision(task.get("base_revision"))
        result = digest(task.get("result_revision"))
        decision = task.get("decision") or {}
        checks = test_evidence(task, before)
        fields = {
            "task_id": key,
            "created_at": recorded_at(task.get("created")),
            "provider": provider(task.get("owner")),
            "base_revision": base,
            "result_digest": result,
        }
        profile = task.get("profile") or {}
        if type(profile.get("version")) is int and profile["version"] >= 0:
            fields["profile_version"] = profile["version"]
        # Fingerprint only resolved evidence available in the bounded view.
        dependencies = task.get("depends_on") or []
        resolved = [
            (
                dep,
                digest(tasks[dep].get("result_revision")),
                revision(tasks[dep].get("commit")),
            )
            for dep in dependencies
            if dep in tasks
        ]
        if (
            resolved
            and len(resolved) == len(dependencies)
            and all(rec[1] for rec in resolved)
        ):
            fields["dependency_fingerprint"] = trees.digest(sorted(resolved))
        actual_tip = tip if task.get("branch") == observed["branch"] else None
        if (
            "profile_version" in fields
            and fields["profile_version"] != state["policy_version"]
        ):
            actual_tip = None
        if task.get("shared_scope") and (
            not state["project"]
            or task.get("scope_policy")
            != trees.digest(sorted(state["project"].exclude))
        ):
            actual_tip = None
        review = review_proven(task, checks, before)
        if review and status in {"APPROVED", "APPLIED"}:
            at = decision["at"]
            yield entry(
                pid,
                "approval-" + key,
                "decision",
                "APPROVED",
                "REVIEW_APPROVED",
                at,
                actual_tip,
                base,
                verified_at=at,
                tests=checks,
                reviewer=decision["reviewer"],
                **fields,
            )
        applied = decision_time(task, "APPLIED", before)
        if (
            review
            and applied
            and lab_metrics.verified_integration(task)
            and revision(task.get("commit"))
        ):
            yield entry(
                pid,
                "applied-" + key,
                "experience",
                "INTEGRATED",
                "INTEGRATION_COMPLETED",
                applied,
                actual_tip,
                revision(task["commit"]),
                verified_at=decision["at"],
                reviewer=decision["reviewer"],
                tests=checks,
                **fields,
            )
        elif status == "REJECTED" and (at := decision_time(task, "REJECTED", before)):
            yield entry(
                pid,
                "rejected-" + key,
                "negative",
                "REJECTED",
                "REVIEW_REJECTED",
                at,
                actual_tip,
                base,
                tests=checks,
                **fields,
            )
        elif (
            revision(task.get("rollback"))
            and (at := recorded_at(task.get("updated")))
            and at <= before
        ):
            yield entry(
                pid,
                "rollback-" + key,
                "negative",
                "ROLLED_BACK",
                "TASK_RECORD",
                at,
                actual_tip,
                revision(task["rollback"]),
                **fields,
            )
        elif (
            status == "PROPOSAL_ACCEPTED"
            and result
            and task.get("operator_ack") == result
            and (at := decision_time(task, "PROPOSAL_ACCEPTED", before))
        ):
            yield entry(
                pid,
                "proposal-" + key,
                "decision",
                "PROPOSAL_ACCEPTED",
                "OPERATOR_ACKNOWLEDGED",
                at,
                actual_tip,
                base,
                verified_at=at,
                **fields,
            )
        evaluation = analysis_record(task, tasks, before)
        if evaluation:
            source, evidence = evaluation
            positive = evidence["value"] == 1
            review = tasks.get(evidence.get("task"), {})
            review_attempts = review.get("attempts", [])
            expected = (
                review_attempts[0].get("inspection", {}).get("files_read")
                if review_attempts
                else None
            )
            yield entry(
                pid,
                "analysis-" + key,
                "experience" if positive else "negative",
                "ANALYSIS_ACCEPTED" if positive else "ANALYSIS_REJECTED",
                source,
                evidence["at"],
                actual_tip,
                base,
                verified_at=evidence["at"],
                review_task=evidence.get("task"),
                files=reviewed_files(task, state, pid, expected),
                **fields,
            )
        elif (
            status in {"REVIEW_PENDING", "FAILED", "REJECTED"}
            and checks
            and checks[-1]["exit"] != 0
        ):
            at = checks[-1]["at"]
            yield entry(
                pid,
                "test-failure-" + key,
                "negative",
                "TEST_FAILED",
                "TEST_COMPLETED",
                at,
                actual_tip,
                base,
                verified_at=at,
                tests=checks,
                **fields,
            )


def belongs(task, key, pid, state, observed):
    repository = task.get("repository_id")
    created = recorded_at(task.get("created"))
    return bool(
        matching(key, TASK_ID)
        and key == task.get("task_id")
        and task.get("project") == pid
        and task.get("root") == str(state["root"])
        and created
        and created <= state["cutoff"]
        and (
            not repository
            or not observed["repository"]
            or repository == observed["repository"]
        )
        and isinstance(task.get("status"), str)
    )


# Decisions require tests, authors, dependencies and the decision itself.
# lab_replay separately fetches receipts for the individual output events.
EXPERIENCE_ROWS = f"""SELECT id,{SUMMARY_BODY} FROM jobs WHERE project=? AND json_extract(body,'$.root')=?
        AND json_extract(body,'$.created')<=? ORDER BY json_extract(body,'$.created') DESC, id DESC LIMIT ?"""


def projection(e, pid, state, observed):
    root, before = state["root"], state["cutoff"]
    rows = e.db.execute(
        EXPERIENCE_ROWS,
        (pid, str(root), before, MAX_TASKS + 1),
    ).fetchall()
    jobs = {}
    for key, raw in rows[:MAX_TASKS]:
        task = json.loads(raw)
        if not belongs(task, key, pid, state, observed):
            continue
        if state["historical"] or state.get("replay") is not None:
            # Mutable rows written later cannot reconstruct owner, decisions,
            # dependency digests or file reads as they were at the cutoff.
            updated = recorded_at(task.get("updated"))
            if not updated or updated > before:
                continue
        jobs[key] = task
    entries = list(task_entries(jobs, state, observed, pid))
    profile = state["profile"]
    if profile:
        stamp = profile.verified_revision or observed["current"]
        for path, oid in observed["docs"].items():
            entries.append(
                entry(
                    pid,
                    "doc-" + trees.digest(path)[:24],
                    "knowledge",
                    "PROFILE_VERIFIED" if profile.verified_revision else "DECLARED",
                    "GIT_PROFILE",
                    state["profile_time"],
                    observed["current"],
                    stamp,
                    profile_version=state["version"],
                    files=[{"path": path, "digest": oid, "algorithm": "git-oid"}],
                )
            )
    entries.sort(key=lambda item: (item["at"] or 0, item["id"]), reverse=True)
    from . import lab_replay

    replay = lab_replay.page(e, pid, state, observed)
    if state.get("replay") is not None:
        replay["decisions"] = observed.get("decisions", [])
    truncated = replay["more"]
    return {
        "version": 1,
        "project": pid,
        "before": before,
        "profile_version": state["version"],
        "current_revision": observed["current"],
        "entries": entries[: state["limit"]],
        **replay,
        "limited": truncated or len(rows) > MAX_TASKS or len(entries) > state["limit"],
    }


def _require_binding(e, pid, state):
    root = registry.verify(e, pid)
    if state.get("replay") is not None:
        require(
            history_registration.latest(e, pid) == state["renamed_at"],
            "registration changed",
        )
    require(
        not e.archived(pid)
        and root == state["root"]
        and (identity(root) if (root / ".git").exists() else None) == state["binding"]
        and profile_at(e, pid, state["cutoff"], state.get("replay"))
        == (state["version"], state["profile"], state["profile_time"]),
        "project changed",
    )
    require(
        profiles.stored(e, pid)[0] == state["policy_version"], "project policy changed"
    )


def require_current(e, pid, state):
    require(e.cfg.state == e.root, "state changed")
    e.assert_current()
    _require_binding(e, pid, state)
    if state["git"]:
        current, git = file_view.project_git(e, pid)
        require(
            current == state["project"] and git.repo == state["git"].repo,
            "project policy changed",
        )


def snapshot(e, pid, *, before=None, limit=40):
    state = request(e, pid, before, limit)
    state["historical"] = before is not None
    observed = read_git(state, pid)
    from . import lab_release

    with lab_release.snapshot(e):
        require_current(e, pid, state)
        result = projection(e, pid, state, observed)
    require_current(e, pid, state)
    return result


def _read_page(cfg, pin, pid, state, observed):
    from . import lab_release, monitor_history

    # No live Engine or cross-thread connection. Pin both ledger watermarks,
    # mutable task rows and their output receipts to one WAL read transaction.
    reader = Store(cfg, read_only=True)
    with closing(reader.db), lab_release.snapshot(reader):
        require(
            monitor_history.identity(reader.root / "state.sqlite") == pin,
            "database changed",
        )
        _require_binding(reader, pid, state)
        result = projection(reader, pid, state, observed)
        reader.assert_current()
        return result


def _writes(db):
    # total_changes covers the service connection. data_version only
    # changes on commits from other connections, including other clients.
    return db.total_changes, db.execute("PRAGMA data_version").fetchone()[0]


def _recheck_retention(e, pid, timeline):
    """Keep the original event cut, but withdraw expired workspace actions."""
    actions = [
        item
        for item in timeline
        if item.get("task_id")
        and (
            item.get("restorable")
            or (item.get("output") or {}).get("status") == "LINKED"
        )
    ]
    if not actions:
        return
    ids = sorted({item["task_id"] for item in actions})
    # One fresh, bounded primary-key lookup. Do not fetch job bodies or
    # rebuild an entire page when unrelated writers advance the WAL.
    state = dict(
        e.db.execute(
            """SELECT id,CASE WHEN json_valid(body) THEN
           coalesce(json_type(body,'$.cleaned'),'false') END
           FROM jobs WHERE id IN (SELECT value FROM json_each(?)) AND project=?""",
            (json.dumps(ids), pid),
        )
    )
    for item in actions:
        flag = state.get(item["task_id"])
        if flag != "false":
            item.pop("restorable", None)
            if "output" in item:
                item["output"] = {"status": "CLEANED" if flag == "true" else "INVALID"}


class HistoryBusy(ValueError):
    """Both reader slots are in use. The caller may retry the same page."""


async def async_snapshot(e, pid, *, before=None, limit=40, replay=None):
    from . import lab_artifacts, monitor_history

    # Operator replay cannot consume the slots for semantic task lookup.
    counter = "experience_readers" if replay is not None else "semantic_history_readers"
    readers = getattr(e, counter, 0)
    if readers >= 2:
        raise HistoryBusy("history busy")
    require(not e.db.in_transaction, "fresh connection required")
    setattr(e, counter, readers + 1)
    try:
        e.assert_current()
        state = request(e, pid, before, limit, replay)
        state["historical"] = (replay or {}).get("historical", before is not None)
        observed = await monitor_history.offload(read_git, state, pid)
        require_current(e, pid, state)
        if replay is not None:
            state["history_scope"] = lab_artifacts.history_binding(e, pid)
            initial_writes = _writes(e.db)
        result = await monitor_history.offload(
            _read_page,
            e.cfg.model_copy(deep=True),
            monitor_history.identity(e.root / "state.sqlite"),
            pid,
            state,
            observed,
        )
        # Revocations committed while the snapshot was open must win.
        require_current(e, pid, state)
        if replay is not None:
            require(
                state["history_scope"] == lab_artifacts.history_binding(e, pid),
                "history scope changed",
            )
            if _writes(e.db) != initial_writes:
                _recheck_retention(e, pid, result["timeline"])
        return result
    finally:
        setattr(e, counter, getattr(e, counter) - 1)


def change_risk(paths, *, overlapping=(), negative_paths=(), dependent_paths=()):
    """Static review hints for already scoped exact relative paths."""
    changed = set(paths)
    codes = []
    if changed.intersection(overlapping):
        codes.append("CONCURRENT_CHANGE")
    if changed.intersection(negative_paths):
        codes.append("PRIOR_NEGATIVE_EVIDENCE")
    if changed.intersection(dependent_paths):
        codes.append("KNOWN_DEPENDENTS")
    for path in changed:
        trees.pathcheck(path)
        parts = PurePosixPath(path.lower()).parts
        if any(
            part
            in {
                "permissions",
                "security",
                "auth",
                "authentication",
                "authorization",
                "migrations",
                "crypto",
            }
            for part in parts
        ):
            codes.append("SENSITIVE_SUBSYSTEM")
        if parts[-1] in {
            "cmakelists.txt",
            "makefile",
            "cargo.lock",
            "package-lock.json",
            "pyproject.toml",
            "package.json",
            "go.mod",
        }:
            codes.append("BUILD_INPUT_CHANGED")
    return {"signals": sorted(set(codes)), "requires_independent_review": True}

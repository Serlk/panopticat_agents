"""Read-only, time-ordered views of existing event and model history."""

import json
import re

from cryptography.fernet import Fernet, InvalidToken

from . import (
    delivery,
    history_window,
    kimi_diagnostic,
    lab_artifacts,
    lab_metrics,
    lab_registry,
    lab_result,
    task_outputs,
    trees,
)
from . import experience as ex
from .policy import SENSITIVE_PATTERN, require
from .store import SUMMARY_BODY

# A cursor conveys a read position, never authorization. Restart discards cursors.
_CURSOR = Fernet(Fernet.generate_key())
MAX_KEY = history_window.MAX_KEY
SKILL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,62}")
GIT_EVENTS = (
    "HEAD_CHANGED",
    "BRANCH_CHANGED",
    "REPOSITORY_STATUS_CHANGED",
    "GIT_HEAD_OBSERVED",
)


def cursor_for(position):
    return _CURSOR.encrypt(lab_registry.encode(position)).decode("ascii")


def resume(cursor, before):
    if cursor is None:
        return {}
    require(
        before is None
        and 0 < len(cursor) <= 2048
        and re.fullmatch(r"[a-zA-Z0-9_-]+={0,2}", cursor),
        "bad cursor",
    )
    try:
        raw = _CURSOR.decrypt(cursor.encode("ascii"), ttl=1800)
    except (InvalidToken, UnicodeError):
        raise ValueError("invalid or expired cursor") from None
    return json.loads(raw)


def upper(last, rank, before):
    # Total order (timestamp, source rank, native id), all descending.
    if not last:
        return before, history_window.PAST_END
    at, source, seq = last
    return at, seq if source == rank else (
        history_window.PAST_END if rank < source else 0
    )


def _frontier(candidates, offset):
    """First unconsumed timestamp of each ledger, including hidden positions.

    Each source contributes up to budget+1 rows, and at most budget rows
    total can be consumed. A missing source is therefore exhausted.
    """
    clocks = [None, None]
    for i in range(offset, len(candidates)):
        (at, rank, _), _item = candidates[i]
        if clocks[rank] is None:
            if not ex.recorded_at(at):
                return None
            clocks[rank] = at
            if clocks[1 - rank] is not None:
                break
    return clocks


def _seek(checkpoint, rank, before):
    # The original exclusive tie bound wins at the same timestamp.
    at, cap = upper(checkpoint.get("last"), rank, before)
    hints = checkpoint.get("frontier")
    if hints is not None:
        clock = hints[rank]
        if clock is None:
            return None
        if clock < at:
            return clock, history_window.PAST_END
    return at, cap


def payload_json(raw):
    try:
        data = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def git_evidence(raw, repo):
    data = payload_json(raw)
    if repo and data.get("repository_id") == repo and data.get("observation") is True:
        return ex.revision(data.get("head"))
    return None


def last_head(e, pid, repo, cutoff, high, tie_limit):
    if not repo:
        return None
    # Merge two ordered index scans. Existing databases retain their original
    # partial index and only add a sparse index for initial observations.
    for at, raw, _ in e.db.execute(
        """SELECT timestamp,sanitized_payload,event_id FROM events WHERE project_id=? AND (timestamp,event_id)<=(?,?) AND
        event_id<=? AND source='git' AND event_type IN ('HEAD_CHANGED','BRANCH_CHANGED','REPOSITORY_STATUS_CHANGED')
        AND CASE WHEN json_valid(sanitized_payload) THEN json_extract(sanitized_payload,'$.repository_id') END=?
        UNION ALL
        SELECT timestamp,sanitized_payload,event_id FROM events WHERE project_id=? AND (timestamp,event_id)<=(?,?) AND
        event_id<=? AND source='git' AND event_type='GIT_HEAD_OBSERVED'
        AND CASE WHEN json_valid(sanitized_payload) THEN json_extract(sanitized_payload,'$.repository_id') END=?
        ORDER BY timestamp DESC,event_id DESC""",
        (pid, cutoff, tie_limit, high, repo) * 2,
    ):
        if oid := git_evidence(raw, repo):
            return {"revision": oid, "at": at}
    return None


def scoped_tasks(e, pid, raw, state, observed):
    ids = {
        row["task_id"]
        for row in raw
        if row["event_type"] in ex.TASK_EVENTS
        and ex.matching(row["task_id"], ex.TASK_ID)
    }
    if not ids:
        return {}
    # A task may occur several times on one page. Any event requiring its
    # receipts wins, regardless of the ordering of the other events.
    outputs = {
        row["task_id"]
        for row in raw
        if state.get("replay") is not None
        and row["task_id"] in ids
        and row["source"] == "worker"
        and row["event_type"] in {"TOOL_COMPLETED", "TEST_COMPLETED", "REVIEW_APPROVED"}
    }
    found = {}
    for key, body in e.db.execute(
        f"""SELECT id,CASE WHEN id IN (SELECT value FROM json_each(?))
            THEN body ELSE {SUMMARY_BODY} END
            FROM jobs WHERE id IN (SELECT value FROM json_each(?)) AND project=?""",
        (json.dumps(sorted(outputs)), json.dumps(sorted(ids)), pid),
    ):
        t = json.loads(body)
        if ex.belongs(t, key, pid, state, observed):
            found[key] = t
    return found


def attempt_details(task, owner, at, data, item):
    index = data.get("attempt")
    attempts = task.get("attempts") or []
    if (
        not isinstance(attempts, list)
        or type(index) is not int
        or not 1 <= index <= len(attempts)
    ):
        return
    attempt = attempts[index - 1]
    if (
        not isinstance(attempt, dict)
        or attempt.get("provider") != owner
        or not ex.recorded_at(attempt.get("at"))
        or attempt["at"] > at
    ):
        return
    item["attempt"] = index
    if base := ex.revision(attempt.get("assigned_base")):
        item["base_revision"] = base
    model = attempt.get("assigned_model")
    if model is not None:
        item["assigned_model"] = lab_metrics.group(
            task, {"provider": owner, "model": model}, False
        )[1]
    version = attempt.get("profile_version")
    if type(version) is int and version >= 0:
        item["profile_version"] = version


def delivery_event(row, task, owner, data):
    """Only trusted, scoped event-time marks. No look-ahead to the final job."""
    ev = data.get("replay")
    if (
        not isinstance(ev, dict)
        or row["source"] != "worker"
        or not owner
        or owner == "unassigned"
    ):
        return None
    kind = row["event_type"]
    mark = ev.get("delivery")
    index = ev.get("attempt")
    assigned = ex.recorded_at(ev.get("assigned_at"))
    attempts = task.get("attempts") or []
    if not (
        type(ev.get("schema")) is int
        and ev["schema"] == 1
        and ev.get("binding") == task.get("history_binding")
        and ev.get("policy") == task.get("history_policy")
        and owner == ev.get("provider")
        and type(index) is int
        and isinstance(attempts, list)
        and 1 <= index <= len(attempts)
        and isinstance(attempts[index - 1], dict)
        and attempts[index - 1].get("provider") == owner
        and assigned
        and task["created"] <= assigned <= row["timestamp"]
        and ex.recorded_at(attempts[index - 1].get("at")) == assigned
        and isinstance(mark, str)
        and mark in delivery.MARKS
    ):
        return None
    fields = {"attempt": index, "delivery": mark, "assigned_at": assigned}
    if kind == "PROVIDER_ASSIGNED":
        if (
            mark != "PREPARED"
            or type(data.get("attempt")) is not int
            or data["attempt"] != index
        ):
            return None
    elif kind == "LAB_ADAPTER_REPLY":
        stamp = ex.recorded_at(ev.get("reply_at"))
        if mark != "RECEIVED" or not stamp or not assigned <= stamp <= row["timestamp"]:
            return None
        fields["reply_at"] = stamp
    else:
        blocked = ev.get("replay_blocked")
        if type(blocked) is not bool or mark == "PREPARED":
            return None
        fields["replay_blocked"] = blocked
        # A later attempt cannot supply diagnostics for an earlier mark.
        attempt = attempts[index - 1]
        detail = ev.get("kimi_diagnostic")
        if (
            kimi_diagnostic.valid(detail)
            and mark == delivery.mark(attempt)
            and detail == kimi_diagnostic.fields(attempt).get("kimi_diagnostic")
        ):
            fields["kimi_diagnostic"] = detail
    return fields


def output_link(row, task, data, item):
    """Match the original publication. No time-based lookup, file IO or current owner."""
    name = row["event_type"]
    command = name == "TOOL_COMPLETED"
    review = name == "REVIEW_APPROVED"
    replay = data.get("replay")
    if task.get("cleaned"):
        return {"status": "CLEANED"}
    field = "command" if command else "check"
    if not isinstance(replay, dict) or field not in replay:
        if command and isinstance(replay, dict) and replay.get("output_limit") is True:
            return {"status": "LIMIT"}
        return {"status": "UNRECORDED"}
    try:
        n = replay[field]
        record = task_outputs.linked_record(task, command=command, number=n)
        if review:
            require(
                item.get("reviewer")
                and item.get("test_at") == record["at"]
                and record["exit"] == 0
                and type(replay.get("test_event")) is int
                and replay["test_event"] == record["event_id"] < row["event_id"]
                and item.get("base_revision") == record["base_revision"],
                "wrong accepted check",
            )
        else:
            require(
                record["event_id"] == row["event_id"]
                and row["timestamp"] == record["at"]
                and type(data.get("exit")) is int
                and data["exit"] == record["exit"],
                "wrong event",
            )
        if command:
            attempt = record["attempt"]
            require(
                type(attempt) is int
                and 1 <= attempt <= len(task["attempts"])
                and item.get("provider")
                == record["source"]
                == task["attempts"][attempt - 1]["provider"]
                and ex.recorded_at(task["attempts"][attempt - 1].get("at"))
                and task["attempts"][attempt - 1]["at"] <= record["at"],
                "wrong command attempt",
            )
            item["attempt"] = attempt
            if rev := ex.revision(record.get("base_revision")):
                item["base_revision"] = rev
            if digest := ex.digest(record.get("revision")):
                item["digest"] = digest
        else:
            require(
                item.get("digest") and item["digest"] == record["revision"],
                "wrong check revision",
            )
        return {
            "status": "LINKED",
            "kind": record["kind"],
            "number": n,
            "event": record["event_id"],
            "ref": task_outputs.reference(task, record),
        }
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return {"status": "INVALID"}


def read_output(e, pid, event_id, ref, offset):
    from .git_center import identify

    require(0 < event_id <= MAX_KEY and ex.digest(ref), "unknown publication")
    state = ex.request(e, pid, None, 1, replay={})
    git = state["git"]
    require(git and git.repo.common == state["root"] / ".git", "no read grant")
    observed = {"repository": identify(git.repo.common)}
    event = e.db.execute(
        """SELECT event_id,timestamp,event_type,source,task_id,agent_id,sanitized_payload
           FROM events WHERE project_id=? AND event_id=? AND timestamp<=?""",
        (pid, event_id, state["cutoff"]),
    ).fetchone()
    require(
        event
        and ex.recorded_at(event["timestamp"])
        and event["event_type"] in ("TEST_COMPLETED", "TOOL_COMPLETED"),
        "not an output event",
    )
    tasks = scoped_tasks(e, pid, [event], state, observed)
    item = project_event(event, tasks, state, observed)
    link = (item or {}).get("output", {})
    require(
        link.get("event") == event_id and link.get("ref") == ref, "output unavailable"
    )
    cmd = link["kind"] == "command"
    page = task_outputs.read(
        e,
        item["task_id"],
        link["number"] if cmd else -1,
        check=None if cmd else link["number"],
        offset=offset,
        expected=ref,
    )
    ex.require_current(e, pid, state)
    return {**page, "ref": ref}


def task_event(row, task, allowed, *, lab=False):
    key, at, name, agent = (
        row["task_id"],
        row["timestamp"],
        row["event_type"],
        row["agent_id"],
    )
    suffix = "-" + key[:8]
    owner = (
        ex.provider(agent.removesuffix(suffix))
        if isinstance(agent, str) and agent.endswith(suffix)
        else None
    )
    data = payload_json(row["sanitized_payload"])
    item = {"task_id": key}
    if owner and owner != "unassigned":
        item["provider"] = owner
    if name in ("LAB_ADAPTER_REPLY", "LAB_PROVIDER_DELIVERY"):
        if (
            not lab
            or not allowed
            or not (fields := delivery_event(row, task, owner, data))
        ):
            return None
        return item | fields
    if (
        name == "PROVIDER_ASSIGNED"
        and allowed
        and owner
        and owner == data.get("provider")
    ):
        attempt_details(task, owner, at, data, item)
        if item.get("attempt"):
            from . import assignment_history

            if not assignment_history.bound(row, task, data, item["attempt"]):
                return None
        if lab and (fields := delivery_event(row, task, owner, data)):
            item.update(fields)
    if (
        name == "FALLBACK_ACTIVATED"
        and owner
        and owner == data.get("to")
        and (previous := ex.provider(data.get("from")))
    ):
        item["previous_provider"] = previous
        if allowed and lab:
            from . import assignment_history

            if number := assignment_history.handoff(row, task, data, owner):
                attempt_details(task, owner, at, {"attempt": number}, item)
            elif "replay" in data:
                return None
    evidence = data.get("replay")
    if (
        name not in ("PROVIDER_ASSIGNED", "FALLBACK_ACTIVATED")
        and allowed
        and row["source"] == "worker"
        and isinstance(evidence, dict)
    ):
        if digest := ex.digest(evidence.get("digest")):
            item["digest"] = digest
        for field in ("revision", "base_revision"):
            if revision := ex.revision(evidence.get(field)):
                item[field] = revision
        if name == "REVIEW_APPROVED" and "digest" in item:
            checked = ex.recorded_at(evidence.get("test_at"))
            reviewer = ex.provider(evidence.get("reviewer"))
            # A handoff can leave the task with a provider that did not
            # author any of its changes. Use only the decision-time snapshot.
            authors = evidence.get("authors") if lab else None
            if (
                not isinstance(authors, list)
                or not authors
                or not all(ex.provider(author) for author in authors)
            ):
                authors = [owner]
            if checked and checked <= at and reviewer and reviewer not in authors:
                item.update(reviewer=reviewer, test_at=checked)
    if (
        name == "TEST_COMPLETED"
        and row["source"] == "worker"
        and type(data.get("exit")) is int
    ):
        item["passed"] = data["exit"] == 0
    if (
        lab
        and allowed
        and row["source"] == "worker"
        and (
            name in ("TEST_COMPLETED", "REVIEW_APPROVED")
            or (name == "TOOL_COMPLETED" and data.get("tool") == "workspace.execute")
        )
    ):
        item["output"] = output_link(row, task, data, item)
        return item
    if name == "TOOL_COMPLETED":
        if not (
            allowed
            and owner in ("codex", "kimi")
            and data.get("tool") == "workspace.read_skill"
            and row["source"] == "worker"
        ):
            return None
        attempt_details(task, owner, at, data, item)
        skill = ex.matching(data.get("skill"), SKILL_ID)
        from . import assignment_history

        if not (
            skill
            and not SENSITIVE_PATTERN.search(skill.encode())
            and assignment_history.read_skill(row, task, data, item, skill)
        ):
            return None
    return item


def restore_binding(identity, project):
    if not identity or not project:
        return None
    return trees.digest([identity, sorted(project.exclude)])


def observation_binding(e, pid, repository):
    """Extra proof for new primary-repository observations only."""
    from .git_center import identify

    try:
        project, git = ex.file_view.project_git(e, pid)
        if (
            git.repo.common == project.root / ".git"
            and identify(git.repo.common) == repository
        ):
            return restore_binding(ex.identity(project.root), project)
    except ex.ERRORS:
        pass
    return None


def project_event(row, tasks, state, observed):
    name = row["event_type"]
    item = {"id": row["event_id"], "at": row["timestamp"], "event": name}
    if source := ex.provider(row["source"]):
        item["source"] = source
    key = row["task_id"]
    if key is not None:
        if name not in ex.TASK_EVENTS or key not in tasks:
            return None
        t = tasks[key]
        policy = (
            trees.digest(sorted(state["project"].exclude)) if state["project"] else None
        )
        authorized = bool(
            policy
            and t.get("history_binding")
            and t["history_binding"] == state["binding"]
            and t.get("history_policy") == policy
            and (not t.get("shared_scope") or t.get("scope_policy") == policy)
        )
        extra = task_event(row, t, authorized, lab=state.get("replay") is not None)
        if extra is None:
            return None
        item.update(extra)
        target = {
            "INTEGRATION_COMPLETED": "commit",
            "INTEGRATION_ROLLED_BACK": "rollback",
        }.get(name)
        if (
            authorized
            and target
            and item.get("revision")
            and item["revision"] == t.get(target)
            and item.get("digest")
            and item["digest"] == t.get("result_revision")
            and observed["repository"]
            and t.get("repository_id") == observed["repository"]
            and t["status"] == "APPLIED"
            and not t.get("cleaned")
            and (not t.get("shared_scope") or t.get("paths"))
        ):
            item["restorable"] = True
    elif name in GIT_EVENTS and row["source"] == "git":
        rev = git_evidence(row["sanitized_payload"], observed["repository"])
        if not rev:
            return None
        item["revision"] = rev
        stamp = payload_json(row["sanitized_payload"]).get("replay")
        expected = restore_binding(state["binding"], state["project"])
        if expected and isinstance(stamp, dict) and stamp.get("binding") == expected:
            item["restorable"] = True
    elif name == "PROFILE_UPDATED":
        version = payload_json(row["sanitized_payload"]).get("version")
        if type(version) is not int or not 1 <= version <= state["version"]:
            return None
        item["profile_version"] = version
    else:
        return None
    return item


def reading_scope(pid, binding, state, repository):
    return lab_registry.sha(
        lab_registry.encode(
            [
                pid,
                binding,
                state.get("renamed_at"),
                state["binding"],
                state["policy_version"],
                repository,
                bool(state["project"]),
                sorted(state["project"].exclude) if state["project"] else None,
            ]
        )
    )


def page(e, pid, state, observed):
    before, limit = state["cutoff"], state["limit"]
    cursor = state.get("replay")
    lab = cursor is not None
    checkpoint = cursor or {}
    binding = state.get("history_scope") if lab else None
    if lab and binding is None:
        binding = lab_artifacts.history_binding(e, pid)
    scope = reading_scope(pid, binding, state, observed["repository"])
    if checkpoint:
        require(scope == checkpoint["scope"], "history scope changed")
        high = checkpoint["high"]
    else:
        high = list(
            e.db.execute("""SELECT coalesce((SELECT max(seq) FROM lab_history),0),
                                   coalesce((SELECT max(event_id) FROM events),0)""").fetchone()
        )
    last = checkpoint.get("last")
    start = last
    budget = limit * 4
    event_start = _seek(checkpoint, 1, before)
    raw = (
        ()
        if event_start is None
        else history_window.rows(
            e.db,
            history_window.EVENTS,
            """event_id,timestamp,event_type,source,task_id,agent_id,sanitized_payload,
                  schema_version,correlation_id""",
            (),
            pid,
            *event_start,
            budget + 1,
            high[1],
        )
    )
    candidates = [((row["timestamp"], 1, row["event_id"]), row) for row in raw]
    if lab and (lab_start := _seek(checkpoint, 0, before)) is not None:
        candidates.extend(
            ((at, 0, seq), item)
            for at, seq, item in lab_artifacts.history_window(
                e, binding, *lab_start, budget + 1, high=high[0]
            )
        )
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    visible = []
    scanned = 0
    # Hydrate at most four windows, only after merging the ledgers. Dense
    # pages need one, while hidden rows still advance the original cursor.
    # A summary from one window must never replace a later check receipt.
    for offset in range(0, min(budget, len(candidates)), limit):
        window = candidates[offset : offset + limit]
        selected = [
            row
            for (at, rank, key), row in window
            if rank and key <= high[rank] and ex.recorded_at(at)
        ]
        tasks = scoped_tasks(e, pid, selected, state, observed)
        moved = {}
        if lab and state.get("renamed_at"):
            from . import assignment_history

            moved = assignment_history.renamed(
                e, pid, selected, tasks, state, observed, high[1]
            )
        for position, row in window:
            scanned += 1
            last = position
            at, rank, key = position
            if key > high[rank] or not ex.recorded_at(at):
                continue
            item = (
                (moved.get(key) or project_event(row, tasks, state, observed))
                if rank
                else row
            )
            if item:
                visible.append(item)
                if len(visible) == limit:
                    break
        if len(visible) == limit:
            break
    more = scanned < len(candidates)
    result = {"timeline": visible, "more": more}
    if lab:
        # At a tied timestamp lab_history (rank 0) precedes events (rank 1).
        # Preserve this boundary when paging, including the Git header.
        tie_limit = checkpoint.get("tie_limit", MAX_KEY)
        result["observed_head"] = last_head(
            e,
            pid,
            observed["repository"],
            before,
            high[1],
            tie_limit,
        )

        initial_historical = state.get("historical", True)

        def position_token(
            position,
            *,
            cutoff=before,
            historical=initial_historical,
            head_tie_limit=tie_limit,
            assessment=None,
            decision=None,
            frontier=None,
        ):
            return cursor_for(
                {
                    **({"evaluation": assessment} if assessment else {}),
                    **({"decision": decision} if decision else {}),
                    **({"frontier": frontier} if frontier is not None else {}),
                    "scope": scope,
                    "before": cutoff,
                    "historical": historical,
                    "high": high,
                    "last": position,
                    "tie_limit": head_tie_limit,
                }
            )

        # A time alone would include later rows at the same timestamp and
        # backdated writes since the operator opened this page. Keep both
        # watermarks and include the selected row in the exclusive query.
        for item in visible:
            key = abs(item["id"])
            rank = int(item["id"] > 0)
            proof = None
            if (
                rank == 0
                and item["event"] in lab_result.EVENTS
                and item.get("version") == 1
            ):
                proof = lab_result.reference(
                    pid, binding, state["policy_version"], item
                )
                item["evaluation"] = True
            item["event_cursor"] = position_token(
                (item["at"], rank, key + 1),
                cutoff=item["at"],
                historical=True,
                head_tie_limit=key if rank else 0,
                assessment=proof,
            )

        # A document reference pins the same event cut as its page. Only
        # operator history has these references, never semantic lookup.
        for doc in observed.get("decisions", ()):
            if doc["status"] == "INDEXED":
                doc["decision_cursor"] = position_token(
                    None,
                    decision=[
                        trees.digest(doc["path"]),
                        doc["profile_version"],
                        doc["revision"],
                        doc["digest"],
                    ],
                )
        result["page_cursor"] = position_token(start, frontier=_frontier(candidates, 0))
        if more:
            result["next_cursor"] = position_token(
                last, frontier=_frontier(candidates, scanned)
            )
    return result

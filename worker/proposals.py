"""Codex returns untrusted text edits, never a command or a host file handle."""

import json
from typing import Literal

from pydantic import Field

from . import trees
from .policy import Strict, require


class Edit(Strict):
    op: Literal["create", "replace", "delete"]
    path: str = Field(min_length=1, max_length=512)
    before: str | None = None
    after: str | None = None


def instructions(revision):
    return (
        "Implementation contract. workspace.execute is ONLY for inspection or dry runs. "
        "It always discards writes. Do not use it to deliver edits. "
        "Return a single JSON object (no markdown) with summary, tests_executed, "
        "known_issues, base_digest and edits. The service will build an isolated review "
        "candidate from edits. Do not include source in summary. "
        f"Copy base_digest exactly: {revision}. "
        'edits is a list of objects. For new files use {"op":"create","path":"relative","after":"full content"}. '
        'For a change use {"op":"replace","path":"relative","before":"exact unique substring","after":"replacement"}. '
        'For deletion use {"op":"delete","path":"relative","before":"full existing text"}. '
        "Use paths relative to /work, UTF-8, max 64 sequential operations. "
        "If unable to propose edits return edits: [] and explain. Never claim integration.\n"
    )


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate field")
    return dict(pairs)


def report(message):
    try:
        obj = json.loads(
            message.strip().removeprefix("```json").removesuffix("```").strip(),
            object_pairs_hook=unique,
        )
        require(
            isinstance(obj, dict)
            and isinstance(obj.get("summary"), str)
            and obj["summary"].strip(),
            "invalid report",
        )
        require(
            isinstance(obj.get("edits"), list) and len(obj["edits"]) <= 64,
            "invalid edits",
        )
        return obj
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid proposal") from exc


def candidate(e, t, files, result, revision):
    from . import routing

    current = e.get(t["task_id"])
    project = e.task_project(t)
    require(
        current["status"] == "RUNNING"
        and current["owner"] == t["owner"] == "codex"
        and current["kind"] == t["kind"] == "task"
        and current["phase"] == t["phase"] == "task"
        and current["attempts"][-1]["at"] == t["attempts"][-1]["at"]
        and not t.get("local_only")
        and not t.get("advisory")
        and (t["mode"] != "SAFE" or t.get("plan_review"))
        and current.get("result_revision") == revision == trees.digest(files)
        and e.providers.data_allowed(t, "codex")
        and not routing.changed(e, t),
        "stale proposal",
    )
    require(result.get("base_digest") == revision, "stale proposal")
    require(
        isinstance(result.get("edits"), list) and len(result["edits"]) <= 64,
        "invalid proposal",
    )
    require(
        result.get("edits")
        and not result["summary"].lstrip().upper().startswith("INCOMPLETE"),
        "no changes",
    )
    limit = routing.execution(e, t).bound
    updated = dict(files)
    created = set()
    removed = set()
    try:
        for raw in result["edits"]:
            edit = Edit.model_validate(raw)
            require("\0" not in (edit.after or ""), "binary input")
            name = edit.path
            trees.pathcheck(name, project.exclude)
            prev = updated.get(name)
            if edit.op == "create":
                require(
                    not prev
                    and name not in removed
                    and edit.before is None
                    and edit.after is not None,
                    "existing file",
                )
                updated[name] = trees.encode(edit.after.encode())
                created.add(name)
                continue
            require(prev and edit.before is not None, "missing input")
            body = trees.raw(prev).decode()
            require("\0" not in body, "binary input")
            if edit.op == "delete":
                require(
                    name not in created and edit.after is None and edit.before == body,
                    "delete mismatch",
                )
                del updated[name]
                removed.add(name)
            else:
                require(
                    edit.after is not None
                    and edit.before
                    and body.count(edit.before) == 1,
                    "replace mismatch",
                )
                updated[name] = trees.encode(
                    body.replace(edit.before, edit.after, 1).encode(), prev[0]
                )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid proposal") from exc
    require(updated != files, "no changes")
    e.scope(t, files, updated)
    return trees.validate(updated, limit, project.exclude)

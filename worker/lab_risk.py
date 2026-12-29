"""Read-only risk hints for saved task snapshots."""

import asyncio
import json
import subprocess
import time
from itertools import islice
from pathlib import Path

from . import experience, file_view, registry, trees
from .admin import identity
from .policy import require

REVIEW = {"REVIEW_PENDING", "APPROVED", "CHANGES_REQUESTED"}
UNINTEGRATED = REVIEW | {"RUNNING", "APPLYING"}
MAX_JOBS = 120
MAX_REVIEW = 30


# Base64 entries from validated trees, capped before copying into the sandbox.
MAX_PAIRS = 24
PAIR_BYTES = 192 * 1024
TOTAL_BYTES = 768 * 1024
FIELDS = (
    "added",
    "removed",
    "modified",
    "public_removed",
    "public_changed",
    "imports_added",
    "imports_removed",
)


MAX_CONSUMERS = 32
CALL_FIELDS = {"files", "callers", "checked", "conflicts", "uncertain"}


def valid_calls(row):
    return (
        isinstance(row, dict)
        and set(row) == CALL_FIELDS | {"partial"}
        and type(row["partial"]) is bool
        and all(type(row[k]) is int and 0 <= row[k] <= TOTAL_BYTES for k in CALL_FIELDS)
        and 0 < row["callers"] <= row["files"] <= MAX_CONSUMERS + MAX_PAIRS
        and row["conflicts"] <= row["checked"] <= 2048
        and row["callers"] <= row["checked"] + row["uncertain"]
    )


def call_scope(task, exclude, game):
    return trees.digest(
        [
            1,
            sorted(exclude),
            game,
            task.get("history_policy"),
            task.get("paths"),
            task.get("shared_scope"),
            task.get("scope_policy"),
        ]
    )


def review_input(task, before, after, exclude, game, pairs, names, left):
    """Pass only immutable Python inputs inside this assignment to the local reader."""
    policy = trees.digest(sorted(exclude))
    if (
        not task.get("history_binding")
        or task.get("history_policy") != policy
        or (task.get("shared_scope") and task.get("scope_policy") != policy)
    ):
        return pairs
    allowed = task.get("paths") or ()

    def assigned(name):
        return not allowed or any(
            name == item or name.startswith(item + "/") for item in allowed
        )

    if not all(assigned(name) for name in names):
        return pairs
    consumers = []
    partial = bool(task.get("omitted"))
    left = min(left, 256 * 1024)
    for name in sorted(after):
        if not name.endswith(".py") or name in names or not assigned(name):
            continue
        if not file_view.permitted(name, exclude, game):
            continue
        if len(consumers) >= MAX_CONSUMERS:
            partial = True
            break
        blob = after[name][1]
        if before.get(name) != after[name] or len(blob) > min(left, PAIR_BYTES):
            partial = True
            continue
        left -= len(blob)
        consumers.append([name, blob])
    ambiguous = []
    for path in [*names, *(path for path, _ in consumers)]:
        other = (
            path.removesuffix("/__init__.py") + ".py"
            if path.endswith("/__init__.py")
            else path[:-3] + "/__init__.py"
        )
        if other in before or other in after:
            ambiguous.append(path)
    return {
        "pairs": pairs,
        "names": names,
        "consumers": consumers,
        "ambiguous": ambiguous,
        "partial": partial or bool(ambiguous),
    }


def valid_counts(row):
    return (
        isinstance(row, dict)
        and set(row) == set(FIELDS)
        and all(
            type(value) is int and 0 <= value <= PAIR_BYTES for value in row.values()
        )
        and row["public_changed"] <= row["modified"]
        and row["public_removed"] <= row["removed"]
    )


def compare(pairs):
    from . import structure

    return structure.parse(pairs, review=True)


async def capture(task, before, after, exclude, *, deadline=None):
    """Terminal read only. Never fetch a repository, parse in the daemon or hold a writer."""
    # Advisory work may use at most one second, reserving time for publication.
    if deadline is not None and deadline - asyncio.get_running_loop().time() < 3:
        return None
    if task.get("phase") != "task" or task.get("script_name") or task.get("read_index"):
        return None
    changed = trees.changed(before, after)[:100]
    game = (
        task["project"] == "vehicledemo"
        or Path(task["root"]).name.casefold() == "vehicledemo"
    )
    pairs = []
    indices = []
    left = TOTAL_BYTES
    for index, name in enumerate(changed):
        if not name.endswith(".py") or not file_view.permitted(name, exclude, game):
            continue
        pair = [files[name][1] if name in files else "" for files in (before, after)]
        size = sum(map(len, pair))
        if size > min(PAIR_BYTES, left):
            continue
        pairs.append(pair)
        indices.append(index)
        left -= size
        if len(pairs) == MAX_PAIRS:
            break
    if not pairs:
        return None
    payload = review_input(
        task, before, after, exclude, game, pairs, [changed[i] for i in indices], left
    )
    try:
        async with asyncio.timeout(1):
            rows = await asyncio.to_thread(compare, payload)
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        subprocess.SubprocessError,
        RecursionError,
        OverflowError,
    ):
        return None
    calls = None
    if isinstance(payload, dict) and isinstance(rows, dict):
        calls = rows.get("calls")
        rows = rows.get("files")
    if not isinstance(rows, list) or len(rows) != len(pairs):
        return None
    # Indices are local to the already persisted sorted path list. No source or symbol names.
    files = [
        [i, row] for i, row in zip(indices, rows, strict=True) if valid_counts(row)
    ]
    if valid_calls(calls) and any(row["public_changed"] for _, row in files):
        return {
            "files": files,
            "calls": calls,
            "scope": call_scope(task, exclude, game),
        }
    return files or None


def binding(task):
    return trees.digest(
        [
            task.get(k)
            for k in (
                "project",
                "root",
                "repository_id",
                "task_id",
                "branch",
                "base_revision",
                "history_binding",
                "base_hash",
                "result_revision",
                "changed",
            )
        ]
    )


def attach(task, evidence):
    task.pop("review_python", None)
    if evidence:
        task["review_python"] = {
            "version": 1,
            "binding": binding(task),
            **(evidence if isinstance(evidence, dict) else {"files": evidence}),
        }


def projection(task, paths):
    data = task.get("review_python")
    changed = task.get("changed")
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(changed, list)
        or len(changed) > 100
        or not experience.digest(task.get("base_hash"))
        or not experience.digest(task.get("result_revision"))
        or task.get("base_hash") == task.get("result_revision")
        or task.get("cleaned")
        or task.get("script_name")
        or data.get("binding") != binding(task)
    ):
        return None
    rows = data.get("files")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_PAIRS:
        return None
    visible = {name for name in paths if name.endswith(".py")}
    counted = set()
    counts = dict.fromkeys(FIELDS, 0)
    for entry in rows:
        if not isinstance(entry, list) or len(entry) != 2:
            return None
        index, row = entry
        if (
            type(index) is not int
            or not 0 <= index < len(changed)
            or not valid_counts(row)
        ):
            return None
        name = changed[index]
        if name not in visible:
            continue
        if name in counted:
            return None
        counted.add(name)
        for key in FIELDS:
            counts[key] += row[key]
    if not counted:
        return None
    return {
        **counts,
        "files": len(counted),
        "visible": len(visible),
        "partial": counted != visible
        or len(changed) >= 100
        or bool(task.get("omitted")),
    }


def visible_changes(task, exclude, vehicledemo):
    paths = task.get("changed")
    if not isinstance(paths, list):
        return set()
    return {
        path for path in paths[:100] if file_view.permitted(path, exclude, vehicledemo)
    }


def last_check(task, now):
    tests = task.get("tests")
    if isinstance(tests, list):
        checks = experience.test_evidence(
            task | {"tests": [item for item in tests[-16:] if isinstance(item, dict)]},
            now,
        )
        return checks[-1] if checks else None
    return None


def assess(task, paths, *, peers, now, call_policy=None):
    """Assess one persisted snapshot against same-project, same-root evidence."""
    result = experience.digest(task.get("result_revision"))
    latest = last_check(task, now)
    if not result:
        tests = "UNKNOWN"
    elif latest is None:
        tests = "NOT_RUN"
    elif latest["exit"] != 0:
        tests = "FAILED"
    elif task.get("tested") == result:
        tests = "PASSED"
    else:
        tests = "UNKNOWN"

    overlapping = set()
    negative_paths = set()
    has_dependent = False
    for other, other_paths, previous_check in peers:
        if other["task_id"] == task["task_id"]:
            continue
        # A same-path observation from another branch is weak evidence of a
        # concurrent edit or a defect on this branch.
        if (other.get("branch"), other.get("repository_id")) != (
            task.get("branch"),
            task.get("repository_id"),
        ):
            continue
        if (
            other["status"] in UNINTEGRATED
            and experience.digest(other.get("result_revision"))
            and other.get("base_hash") != other.get("result_revision")
        ):
            overlapping.update(other_paths)
        if (
            previous_check
            and previous_check["exit"] != 0
            and experience.revision(task.get("base_revision"))
            and other.get("base_revision") == task["base_revision"]
        ):
            negative_paths.update(other_paths)
        dependencies = other.get("depends_on")
        if isinstance(dependencies, list) and task["task_id"] in dependencies[:64]:
            has_dependent = True

    hints = experience.change_risk(
        paths, overlapping=overlapping, negative_paths=negative_paths
    )
    if tests == "FAILED":
        hints["signals"].append("REVISION_TESTS_FAILED")
    if has_dependent:
        hints["signals"].append("DOWNSTREAM_TASK")
    changed = task.get("changed")
    if (
        task.get("omitted")
        or task.get("script_name")
        or not isinstance(changed, list)
        or len(changed) >= 100
    ):
        hints["signals"].append("INCOMPLETE_CHANGE_EVIDENCE")
    facts = projection(task, paths)
    symbols = dependencies = compatibility = "UNKNOWN"
    calls = None
    if facts:
        if facts["added"] or facts["removed"] or facts["modified"]:
            symbols = "OBSERVED"
        if facts["imports_added"] or facts["imports_removed"]:
            dependencies = "IMPORTS_CHANGED"
            hints["signals"].append("PYTHON_IMPORTS_CHANGED")
        if facts["public_removed"] or facts["public_changed"]:
            hints["signals"].append("PYTHON_PUBLIC_DECLARATION_CHANGED")
        if facts["partial"] and "INCOMPLETE_CHANGE_EVIDENCE" not in hints["signals"]:
            hints["signals"].append("INCOMPLETE_CHANGE_EVIDENCE")
        info = task["review_python"]
        if (
            call_policy is not None
            and info.get("scope") == call_policy
            and facts["public_changed"]
            and valid_calls(info.get("calls"))
        ):
            calls = info["calls"]
            dependencies = "STATIC_CALLS"
            if calls["conflicts"]:
                compatibility = "POSSIBLE_BREAK"
                hints["signals"].append("PYTHON_ARGUMENT_CONFLICT")
    return {
        **({"calls": calls} if calls else {}),
        **({"python": facts} if facts else {}),
        "task_id": task["task_id"],
        "result_digest": result,
        **hints,
        "checks": {
            "revision_tests": tests,
            "dependents": "OBSERVED" if has_dependent else "UNKNOWN",
            "source_dependencies": dependencies,
            "changed_symbols": symbols,
            "file_ownership": "UNKNOWN",
            "api_compatibility": compatibility,
            "test_coverage": "UNKNOWN",
        },
    }


def project_risks(e, pid):
    """Use only the current project binding and existing job records."""
    root = registry.verify(e, pid)
    require(not e.archived(pid), "inactive project")
    current = identity(root) if (root / ".git").is_dir() else None
    policy = e.cfg.allowed_projects.get(pid)
    if policy:
        require(policy.root == root, "project root changed")
        require(
            not policy.identity or policy.identity == identity(root),
            "repository replaced",
        )
    if not policy and current and hasattr(e, "providers"):
        from . import cloud

        policy = cloud.policy(e, pid)
    exclude = policy.exclude if policy else ()
    vehicledemo = pid == "vehicledemo" or root.name.casefold() == "vehicledemo"
    now = time.time()
    peers = []
    for key, raw in e.db.execute(
        """SELECT id,body FROM jobs WHERE project=? AND json_extract(body,'$.root')=?
        ORDER BY rowid DESC LIMIT ?""",
        (pid, str(root), MAX_JOBS),
    ):
        task = json.loads(raw)
        if task.get("history_binding") and task["history_binding"] != current:
            continue
        if not current or task.get("history_binding") != current:
            task.pop("review_python", None)
        if (
            experience.matching(key, experience.TASK_ID)
            and task.get("task_id") == key
            and task.get("project") == pid
            and task.get("phase") == "task"
            and isinstance(task.get("status"), str)
        ):
            peers.append(
                (task, visible_changes(task, exclude, vehicledemo), last_check(task, now))
            )
    candidates = ((task, paths) for task, paths, _ in peers if task["status"] in REVIEW)
    return [
        assess(
            task,
            paths,
            peers=peers,
            now=now,
            call_policy=call_scope(task, exclude, vehicledemo)
            if policy and current and policy.root == root
            else None,
        )
        for task, paths in islice(candidates, MAX_REVIEW)
    ]

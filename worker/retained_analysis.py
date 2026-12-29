"""Private continuity evidence for statistics only. Never a live rating or an approval.

The trusted ledger owns both digests. They detect stale joins, not malicious
writes by the database owner. The request, answer and review are not copied.
"""

import re

from . import trees

ERASED = {
    "task": "",
    "criteria": [],
    "summary": "",
    "claims": {},
    "feedback": "",
    "plan": "",
}
HEX = re.compile("[0-9a-f]{64}")
# Keep explicit fields. In particular, updated, notification state and the
# presence of a workspace are intentionally not part of a decision.
FIELDS = (
    "project",
    "root",
    "history_binding",
    "history_policy",
    "repository_id",
    "task_id",
    "kind",
    "phase",
    "role",
    "category",
    "complexity",
    "risk",
    "mode",
    "created",
    "status",
    "iterations",
    "rollback",
    "provider",
    "owner",
    "authors",
    "base_revision",
    "branch",
    "base_hash",
    "result_revision",
    "expected_revision",
    "paths",
    "depends_on",
    "profile",
    "restrictions",
    "omitted",
    "local_only",
    "static_read",
    "shared_scope",
    "scope_policy",
    "required_tools",
    "required_skills",
    "required_capabilities",
    "attempts",
    "advisory",
    "analysis_verdict",
    "operator_rating",
    "codex_rating",
    "assessment_by_v1",
    "triage",
    "order_digest",
    "read_contract",
)


def _content(t):
    return trees.digest(
        ["assessment-content-v1", t["task_id"], [t.get(k) for k in ERASED]]
    )


def _binding(t):
    if t.get("cleaned"):
        content = t.get("erased_analysis_v1")
        if not (
            t["cleaned"] is True
            and isinstance(content, str)
            and HEX.fullmatch(content)
            and all(t.get(k) == v for k, v in ERASED.items())
        ):
            return None
    else:
        content = _content(t)
    return trees.digest(["assessment-row-v1", content, [t.get(k) for k in FIELDS]])


def seal(t, review=None):
    """Called only at the two trusted decision writers, before the same save."""
    t["assessment_by_v1"] = "codex_rating" if review is not None else "operator_rating"
    t["assessment_v1"] = trees.digest(
        ["assessment-v1", _binding(t), _binding(review) if review else None]
    )


def redact(t):
    # The source and its reviewer can expire in either order. Never acquire
    # a second task lock, create a rating or try to reconstruct a lost one.
    if t.get("assessment_v1") or (
        (t.get("advisory") or {}).get("analysis")
        and t.get("analysis_verdict") in (-1, 1)
    ):
        t["erased_analysis_v1"] = _content(t)
    t.update(
        cleaned=True, task="", criteria=[], summary="", claims={}, feedback="", plan=""
    )


def grant(e, pid):
    from . import admin, registry

    try:
        p = e.project(pid)
        root = registry.verify(e, pid)
        if not e.archived(pid) and root == p.root and (root / ".git").is_dir():
            return (str(root), admin.identity(root), trees.digest(sorted(p.exclude)))
    except (ValueError, RuntimeError, OSError):
        pass
    return None


def matches(t, pin):
    return bool(
        pin
        and (t.get("root"), t.get("history_binding"), t.get("history_policy")) == pin
        and (not t.get("shared_scope") or t.get("scope_policy") == pin[-1])
    )


def historical(t, reviews, pin):
    """Resolve a past decision only within a freshly authorized analytical view."""
    proof = t.get("assessment_v1")
    if not (
        proof
        and matches(t, pin)
        and t.get("kind") in ("analyze", "research")
        and t.get("status") == "COMPLETED"
        and not t.get("rollback")
        and t.get("base_hash")
        and t["base_hash"] == t.get("result_revision")
        and t.get("repository_id")
        and t.get("branch")
        and t.get("base_revision")
    ):
        return None
    # A resumed read can carry an operator stamp from a previous attempt.
    writer = t.get("assessment_by_v1")
    if writer not in ("operator_rating", "codex_rating"):
        return None
    rating = t.get(writer) or {}
    value, at = rating.get("value"), rating.get("at")
    if (
        type(value) is not int
        or value not in (-1, 1)
        or type(at) not in (int, float)
        or not 0 < at < 10**12
    ):
        return None
    peer = None
    if writer == "codex_rating":
        linked = [r for r in reviews if r.get("task_id") == rating.get("task")]
        if len(linked) != 1:
            return None
        r = linked[0]
        link = r.get("advisory") or {}
        attempts = r.get("attempts") or []
        if not (
            matches(r, pin)
            and r.get("project") == t["project"]
            and r.get("repository_id") == t["repository_id"]
            and r.get("base_revision") == link.get("base") == t["base_revision"]
            and r.get("branch") == link.get("branch") == t["branch"]
            and link.get("source") == t["task_id"]
            and link.get("analysis") == rating.get("stamp")
            and link.get("digest") == t["result_revision"]
            and r.get("status") == "COMPLETED"
            and r.get("role") == "code_reviewer"
            and r.get("owner") == r.get("provider") == "codex"
            and r.get("analysis_verdict") == value
            and r.get("paths") == t.get("paths")
            and len(attempts) == 1
            and attempts[0].get("failed") is False
            and attempts[0].get("provider") == "codex"
            and attempts[0].get("end") == at
        ):
            return None
        peer = _binding(r)
        if not peer:
            return None
    source = _binding(t)
    if source and trees.digest(["assessment-v1", source, peer]) == proof:
        return value == 1, at
    return None


class Grants:
    """One request only. The reader thread never receives an Engine or DB writer.

    Reuse approved policies from the ordinary project list. Resolve roots only
    for historical rows that need a receipt and check them again before delivery.
    """

    def __init__(self):
        self.projects = {}
        self.used = {}

    def get(self, pid):
        from . import admin

        if pid not in self.used and pid in self.projects:
            p = self.projects[pid]
            try:
                root = p.root
                if (root / ".git").is_dir():
                    self.used[pid] = (
                        str(root),
                        admin.identity(root),
                        trees.digest(sorted(p.exclude)),
                    )
            except (OSError, ValueError, RuntimeError):
                return None
        return self.used.get(pid)

    def current(self, e):
        return all(grant(e, pid) == pin for pid, pin in self.used.items())

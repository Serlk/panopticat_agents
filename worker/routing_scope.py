"""Fresh project identity for operational routing evidence, never a grant."""

from dataclasses import dataclass

from . import registry, trees

# This non-authoritative prefix is only a seek key. Prefix collisions
# must still pass the full SQL predicate and Python identity comparison.
BUCKET = """CASE WHEN json_valid(body) THEN
    substr(coalesce(json_extract(body,'$.read_pin'), json_extract(body,'$.routing_pin'),
                    json_extract(body,'$.history_binding')),1,10)
    || substr(json_extract(body,'$.history_policy'),1,10)
    || coalesce(json_type(body,'$.shared_scope'),'false') END"""


@dataclass(frozen=True)
class Scope:
    project: str
    root: str
    binding: str | None
    policy: str
    shared: bool
    read_pin: str | None = None
    linked: str | None = None
    model: str | None = None

    def fields(self):
        return {
            "project": self.project,
            "root": self.root,
            "history_binding": self.binding,
            "history_policy": self.policy,
            "read_pin": self.read_pin,
            "routing_pin": self.linked,
            "strata_model": self.model,
        }

    def matches(self, t, *, reviews=False):
        shared = t.get("shared_scope", False)
        return (
            type(shared) is bool
            and (shared == self.shared or (reviews and t.get("advisory") is not None))
            and (not shared or t.get("scope_policy") == self.policy)
            and all(t.get(key) == value for key, value in self.fields().items())
        )

    def bucket(self):
        pin = self.read_pin or self.linked or self.binding
        return pin[:10] + self.policy[:10] + ("true" if self.shared else "false")

    def sql(self, *, reviews=False):
        # Column names are from fields() only. Null and absent optional pins
        # are equivalent. Enforce the full match before each recency limit.
        fields = self.fields()
        checks = [f"json_extract(body,'$.{key}') IS ?" for key in fields]
        same = "coalesce(json_type(body,'$.shared_scope'),'false')=?"
        if reviews:
            same = f"({same} OR json_extract(body,'$.advisory') IS NOT NULL)"
        checks += [
            same,
            """(coalesce(json_type(body,'$.shared_scope'),'false')='false'
              OR (json_type(body,'$.shared_scope')='true' AND json_extract(body,'$.scope_policy')=?))""",
        ]
        return "CASE WHEN json_valid(body) THEN " + " AND ".join(checks) + " END", (
            *fields.values(),
            "true" if self.shared else "false",
            self.policy,
        )


def current(e, pid, *, shared=False, access=None):
    """Use only the resolved project or ReadRoot from the current permission check."""
    from . import admin, cloud, strata_access

    try:
        p = access if access is not None else e.project(pid)
        root = registry.verify(e, pid)
        if p.root != root or e.archived(pid) or type(shared) is not bool:
            return None
        policy = trees.digest(sorted(p.exclude))
        binding = admin.identity(root) if (root / ".git").is_dir() else None
        if isinstance(p, strata_access.ReadRoot):
            return Scope(
                pid,
                str(root),
                binding,
                policy,
                shared,
                read_pin=p.pin,
                model=e.cfg.strata.model,
            )
        if isinstance(p, cloud.Linked):
            pin = e.providers.read("cloud-root/" + pid).get("linked")
            if not pin or binding or pin != strata_access.resolve(e, pid).pin:
                return None
            return Scope(pid, str(root), None, policy, shared, linked=pin)
        if binding and (not p.identity or binding == p.identity):
            return Scope(pid, str(root), binding, policy, shared)
    except (ValueError, KeyError, OSError, RuntimeError):
        return None
    return None


def for_task(e, t, access):
    scope = current(e, t["project"], shared=t.get("shared_scope", False), access=access)
    return scope if scope and scope.matches(t) else None


def permissions(e, pid):
    """Private snapshot for one operator request. No provider probes or model calls."""
    from . import cloud, profiles
    from .policy import require

    profile = profiles.stored(e, pid)[1]
    require(
        not e.archived(pid) and profile.lifecycle_stage not in ("ARCHIVED", "PAUSED"),
        "inactive",
    )
    available = cloud.summary(e, pid, profile)
    choices = {}
    for shared in (False, True):
        if available["allowed"] and (
            not shared
            or e.providers.data_allowed({"project": pid}, "codex", client=True)
        ):
            scope = current(e, pid, shared=shared)
            if scope:
                choices[scope] = tuple(
                    sorted(set(available["providers"]) & {"codex", "kimi"})
                )
        if e.providers.strata_allowed(pid, shared=shared):
            grant = e.read_project(pid, shared=shared)
            scope = current(e, pid, access=grant, shared=shared)
            if scope:
                choices[scope] = ("strata",)
    choices = {k: v for k, v in choices.items() if v}
    require(choices, "unavailable")
    return choices


def report(cfg, pid, choices):
    import json
    import sqlite3
    import time
    from contextlib import closing

    from . import lab_release, supervision
    from .policy import require
    from .store import Store

    reader = Store(cfg, read_only=True)
    total = 8 * 1024 * 1024
    limit = 4096
    groups = {scope: [] for scope in choices}
    with closing(reader.db), lab_release.snapshot(reader):
        indexes = reader.routing_index_status()
        reader.db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, total)
        for i, (ident, body) in enumerate(reader.rating_rows(pid, choices, limit + 1)):
            total -= len(body.encode())
            require(i < limit and total >= 0, "history too large")
            t = json.loads(body)
            require(t["project"] == pid and t["task_id"] == ident, "invalid ledger")
            for scope, jobs in groups.items():
                if scope.matches(t, reviews=True):
                    jobs.append(t)
    rows = []
    for scope, jobs in groups.items():
        for item in supervision.scores(jobs).values():
            if (
                item["provider"] in choices[scope]
                and item["category"] in supervision.LOW
                and item["role"]
                in ("developer", "researcher", "technical_writer", "qa_engineer")
                and item["kind"] in (*supervision.READ, "task")
            ):
                rows.append(dict(item, shared=scope.shared))
    return {"at": time.time(), "project": pid, "samples": rows, "indexes": indexes}

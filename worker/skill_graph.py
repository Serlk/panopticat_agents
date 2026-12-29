"""Compatibility of an already authorized catalog. No grants, file I/O or activation."""

from dataclasses import dataclass

from . import profiles as pf
from .policy import require

ADVISORY_BYTES = 32768


@dataclass(frozen=True)
class Entry:
    scope: str
    digest: str
    size: int
    description: str
    origin: str = "project"


@dataclass(frozen=True)
class Bundle:
    hashes: dict[str, str]
    size: int
    missing: tuple[str, ...] = ()
    blocked: str = ""


def closure(policy, names):
    """Stable dependency-first order. No dependency can add a catalog entry."""
    ordered, visiting = {}, set()

    def visit(name):
        require(name not in visiting, "cyclic skill dependency")
        if name in ordered:
            return
        visiting.add(name)
        for dependency in policy.requires.get(name, ()):
            visit(dependency)
        visiting.remove(name)
        ordered[name] = None

    for name in sorted(names):
        visit(name)
    return list(ordered)


def conflict(policy, names):
    return any(
        name in names and not names.isdisjoint(group)
        for name, group in policy.conflicts.items()
    )


def validate(policy, scopes):
    forbidden = set(policy.forbidden)
    require(
        len(forbidden) == len(policy.forbidden)
        and forbidden <= scopes.keys()
        and not forbidden.intersection({"task-report", "review-feedback"}),
        "invalid forbidden skill",
    )
    for table in (policy.requires, policy.conflicts):
        for name, refs in table.items():
            require(
                name in scopes
                and refs
                and len(refs) == len(set(refs))
                and name not in refs
                and set(refs) <= scopes.keys(),
                "invalid skill reference",
            )
            if table is policy.requires:
                require(
                    all(scopes[target] in {"shared", scopes[name]} for target in refs),
                    "cross-scope skill dependency",
                )
    for name in policy.requires:
        bundle = set(closure(policy, [name]))
        require(not conflict(policy, bundle), "conflict inside skill dependencies")
        require(
            name in forbidden or not bundle.intersection(forbidden),
            "forbidden dependency",
        )


@dataclass(frozen=True)
class Catalog:
    policy: pf.SkillPolicy
    entries: dict[str, Entry]
    scopes: dict[str, str]

    def names(self):
        names = {scope: [] for scope in ("codex", "kimi", "shared")}
        for name, entry in self.entries.items():
            names[entry.scope].append(name)
        names["codex"] += pf.GLOBAL
        return names

    def available(self, name, agent):
        return name in self.entries and self.entries[name].scope in (agent, "shared")

    def bundle(self, category, extra, agent):
        # A skill outside this agent's scope must not disclose its dependencies.
        roots = {n for n in extra if self.available(n, agent)}
        missing = tuple(sorted(set(extra) - roots))
        for name in (pf.SKILLS.get(category), "task-report", "review-feedback"):
            if name and self.scopes.get(name) in (agent, "shared"):
                if not self.available(name, agent):
                    return Bundle({}, 0, missing, "forbidden")
                roots.add(name)
        names = closure(self.policy, roots)
        if conflict(self.policy, set(names)):
            return Bundle({}, 0, missing, "conflict")
        total = sum(self.entries[n].size for n in names)
        if total > (self.policy.max_bytes or ADVISORY_BYTES):
            return Bundle({}, 0, missing, "budget")
        return Bundle({n: self.entries[n].digest for n in names}, total, missing)

    def suggest(self, fixed, ranked, limit, agent):
        """Greedy compatible top-K. Never evict mandatory context to fit a hint."""
        budget = self.policy.max_bytes or ADVISORY_BYTES
        chosen, used = set(fixed.hashes), fixed.size
        accepted, skipped = [], []
        if not fixed.blocked and not fixed.missing:
            for item in ranked:
                if len(accepted) >= limit:
                    break
                name = item["name"]
                if name in chosen or not self.available(name, agent):
                    continue
                new = [k for k in closure(self.policy, [name]) if k not in chosen]
                added = sum(self.entries[k].size for k in new)
                reason = (
                    "conflict"
                    if conflict(self.policy, chosen.union(new))
                    else "budget"
                    if used + added > budget
                    else ""
                )
                if reason:
                    skipped.append({"name": name, "reason": reason})
                    continue
                accepted.append(
                    item
                    | {
                        "dependencies": new[:-1],
                        "added_bytes": added,
                        "digest": self.entries[name].digest,
                    }
                )
                chosen.update(new)
                used += added
        return accepted, {
            "mandatory_bytes": fixed.size,
            "proposed_bytes": used,
            "budget_bytes": budget,
            "blocked": fixed.blocked,
            "excluded": skipped,
        }

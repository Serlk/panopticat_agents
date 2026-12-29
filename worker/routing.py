"""Shared quota pools, one persisted queue, bounded priority with project rotation."""

import time
from collections import Counter

from . import context, registry, routing_scope, skill_graph, toolset
from . import profiles as pf
from .policy import Limits, require
from .store import dependency_failed, dependency_ready


def rule_for(p, cat):
    if cat in pf.OWNED:
        return p.routing.get(cat, pf.Rule()).model_copy(
            update={
                "preferred_agent": "codex",
                "allowed_agents": ["codex"],
                "parallelizable": False,
            }
        )
    template = pf.templates()[p.project_type]
    if cat in p.routing:
        return p.routing[cat]
    preferred = template.preferred.get(
        cat, "codex" if cat == "complex_implementation" else "kimi"
    )
    return pf.Rule(preferred_agent=preferred)


def decide(
    e,
    p,
    cat,
    *,
    complexity="normal",
    critical=False,
    values=None,
    dependencies=(),
    required_tools=(),
    required_skills=(),
    revision=None,
    shared=False,
    access=None,
):
    rule = rule_for(p, cat)
    v = values or pf.effective(e, p)["values"]
    options = e.options()
    skills = set(rule.required_skills) | set(required_skills)
    needed = set(rule.required_tools) | set(required_tools)
    catalog = context.catalog(e, p)
    bundles, versions = {}, {}
    for k in ("kimi", "codex"):
        bundles[k], active = context.scoped_bundle(
            e, p, catalog, cat, skills, k, revision=revision
        )
        if active:
            versions[k] = active.digest
    # Freeze all explicit prerequisites. The static reader and reuse proof
    # consume the same contract even after a provider handoff.
    skills = set(skill_graph.closure(p.skill_policy, skills))
    selected, codex = bundles["kimi"].hashes, bundles["codex"].hashes
    # A default skill may have a prerequisite specific to this provider.
    reads = {
        k: sorted(names)
        for k, b in bundles.items()
        if (names := context.prerequisites(p, b.hashes) - skills)
    }
    blocked = {k: b.blocked for k, b in bundles.items() if b.blocked}
    candidates = {k for k, b in bundles.items() if not b.blocked and not b.missing}
    ready = context.tools(v["tools"])
    b = e.availability()
    scope = routing_scope.current(e, p.project_id, shared=shared, access=access)
    history = e.routing_jobs(p.project_id, cat, scope=scope)
    active = sum(t["status"] == "RUNNING" for t in history)
    recent = [
        t
        for t in history
        if scope
        and scope.matches(t)
        and t.get("category") == cat
        and t["status"] in {"FAILED", "APPLIED", "COMPLETED", "REJECTED"}
    ][:6]
    safe = bool(
        critical
        or v["safe"]
        or rule.risk_level == "critical"
        or cat in pf.HIGH
        or options["mode"] == "SAFE"
    )
    reason = "profile_preference"
    owner = rule.preferred_agent
    for condition, why in (
        (
            e.archived(p.project_id) or p.lifecycle_stage == "ARCHIVED",
            "archived_project",
        ),
        (cat in pf.OWNED, "codex_authority"),
        (not registry.permit(e, p.project_id), "not_enrolled"),
        (not p.kimi_enabled or "kimi" not in rule.allowed_agents, "project_policy"),
        (options["pause_kimi"] or options["force_codex"], "local_routing"),
        (b["state"] == "OPEN" or b["probe"], b["reason"] or "probe"),
        (not candidates, "skill_policy" if blocked else "missing_skill"),
        (
            needed
            - set(ready["available"])
            - set(context.tools(toolset.BASELINE)["available"]),
            "missing_tool",
        ),
        (
            any(dependency_failed(e.get(k)) for k in dependencies),
            "dependency",
        ),
        (
            len(recent) >= 4
            and sum(
                (t["status"] == "REJECTED" or t.get("reason") == "review_limit")
                for t in recent
            )
            >= 4,
            "recent_failures",
        ),
        (complexity == "small" and active >= v["max_kimi_workers"], "busy_small_task"),
        (
            complexity == "large"
            and cat == "routine_implementation"
            and cat not in p.routing
            and options["mode"] != "AGGRESSIVE",
            "complexity",
        ),
    ):
        if condition:
            owner, reason = "codex", why
            break
    if owner == "kimi" and "kimi" not in candidates and reason == "profile_preference":
        owner, reason = "codex", "skill_scope"
    if (
        owner == "codex"
        and reason == "profile_preference"
        and "codex" not in candidates
        and "kimi" in candidates
        and "kimi" in rule.allowed_agents
    ):
        owner, reason = "kimi", "skill_scope"
    if owner == "kimi" and (
        active >= v["max_kimi_workers"]
        or options["paused"]
        or p.lifecycle_stage == "PAUSED"
    ):
        reason = "waiting_for_slot"
    return {
        "agent": owner,
        "reason": reason,
        "category": cat,
        "safe": safe,
        "selected": selected,
        "codex_selected": codex,
        **({"skill_versions": versions} if versions else {}),
        **({"skill_reads": reads} if reads else {}),
        **({"skill_blocks": blocked} if blocked else {}),
        "parallel": rule.parallelizable,
        "tools": ready["available"],
        "required_tools": sorted(needed),
        "required_skills": sorted(skills),
        "reviewer": p.security.reviewer,
        "fallback": rule.fallback_agent,
    }


def default_category(kind):
    """Category fallback shared by scheduling and isolated rule replay."""
    return {
        "research": "research",
        "plan": "source_analysis",
        "analyze": "source_analysis",
    }.get(kind, "routine_implementation")


def snapshot(e, j, *, revision=None, shared=False, access=None):
    version, p = pf.stored(e, j.project)
    values = pf.effective(e, p, j.restrictions)["values"]
    cat = j.category or default_category(j.kind)
    for dep in j.depends_on:
        require(e.task(dep)["project"] == j.project, "foreign dependency")
    result = decide(
        e,
        p,
        cat,
        complexity=j.complexity,
        critical=j.risk == "critical",
        values=values,
        dependencies=j.depends_on,
        required_tools=j.required_tools,
        required_skills=j.required_skills,
        revision=revision,
        shared=shared,
        access=access,
    )
    if j.provider == "strata":
        require(
            not (
                set(result["required_tools"])
                - set(result["tools"])
                - set(toolset.BASELINE)
            ),
            "missing tool",
        )
        require(not result["required_skills"], "unsupported Strata skills")
        result.update(
            agent="strata", reason="local_analysis", selected=[], role="researcher"
        )
    if j.milestone:
        import json

        info = json.loads(
            e.db.execute(
                "SELECT info FROM registry WHERE id=?", (j.project,)
            ).fetchone()[0]
        )
        require(j.milestone in info["milestones"], "unknown milestone")
    return {
        **result,
        "version": version,
        "type": p.project_type,
        "role": j.role,
        "approval": values["require_user_approval"],
        "timeout": values["task_timeout_seconds"],
        "max_workers": values["max_kimi_workers"],
        "limits": {k: values[k] for k in Limits.model_fields},
        "knowledge": p.knowledge[:8],
        "checks": (values["checks"] + p.review_checks)[:8],
    }


def execution(e, t):
    """Clone per job. A policy edit never mutates an in-flight settings object."""
    frozen = t.get("profile")
    cfg = e.cfg.model_copy(deep=True)
    if frozen:
        cfg._tools = list(frozen["tools"])
        cfg.task_timeout = min(cfg.task_timeout, frozen["timeout"])
        for k, v in frozen["limits"].items():
            setattr(cfg.resource_limits, k, min(v, getattr(cfg.resource_limits, k)))
    if t.get("project"):
        _, current = pf.stored(e, t["project"])
        now = pf.effective(e, current)["values"]
        cfg._tools = sorted(
            set(cfg._tools if frozen else now["tools"]) & set(now["tools"])
        )
        cfg.task_timeout = min(cfg.task_timeout, now["task_timeout_seconds"])
        for k in Limits.model_fields:
            setattr(
                cfg.resource_limits, k, min(now[k], getattr(cfg.resource_limits, k))
            )
    return cfg


def changed(e, t, *, checked_revision=None):
    frozen = t.get("profile")
    version, p = pf.stored(e, t["project"])
    if not frozen:
        return bool(version)
    owner = t.get("owner")
    if owner in ("codex", "kimi") and not context.matches_selection(
        e, p, frozen, owner, checked_revision=checked_revision
    ):
        return True
    if frozen["version"] == version:
        return bool(
            (
                e.cfg.default_mode == "SAFE"
                or e.options()["mode"] == "SAFE"
                or e.task_project(t).safe_only
            )
            and t["mode"] != "SAFE"
        )
    v = pf.effective(e, p)["values"]
    rule = rule_for(p, frozen["category"])
    return (
        (
            (
                t.get("owner") == "kimi"
                or (t.get("owner") == "unassigned" and frozen.get("agent") == "kimi")
            )
            and not p.kimi_enabled
        )
        or p.project_type != frozen["type"]
        or (frozen["parallel"] and not rule.parallelizable)
        or (
            frozen["category"] in p.routing
            and t.get("owner") not in [None, "unassigned", *rule.allowed_agents]
        )
        or (v["safe"] or rule.risk_level == "critical")
        and t["mode"] != "SAFE"
        or not set(frozen["tools"]) <= set(v["tools"])
        or v["task_timeout_seconds"] < frozen["timeout"]
        or any(v[k] < val for k, val in frozen["limits"].items())
        or not set(rule.required_tools) <= set(frozen["tools"] + toolset.BASELINE)
        or not set(rule.required_skills) <= set(frozen["required_skills"])
    )


def ready(e):
    from . import codex_pressure, lab_jobs, lab_workloads

    level = codex_pressure.applied(e)
    jobs = e.scheduling_jobs() + lab_jobs.pending(e)
    training_turn = lab_workloads.training_turn(e)
    state = {x["task_id"]: x for x in jobs}
    allocated = {x["task_id"]: x["project"] for x in jobs if x["status"] == "RUNNING"}
    allocated.update(e.reserved)
    running = Counter(allocated.values())
    serial = {
        x["project"]
        for x in jobs
        if x["status"] == "RUNNING" and not x.get("profile", {}).get("parallel", True)
    }
    profiles = {}
    for x in jobs:
        if x["status"] != "QUEUED":
            continue
        pid = x["project"]
        if pid not in profiles:
            profiles[pid] = pf.stored(e, pid)[1]
    busy = level == 2 and (bool(allocated) or codex_pressure.occupied(e))
    contenders = {}
    now = time.time()
    turns = dict(e.db.execute("SELECT project,turn FROM admissions"))
    epoch = max(turns.values(), default=0) + 1
    for x in jobs:
        if x["status"] != "QUEUED":
            continue
        pid = x["project"]
        p = profiles[pid]
        if e.archived(pid) or p.lifecycle_stage in ("PAUSED", "ARCHIVED"):
            continue
        if x["kind"] != "TRAINING_JOB" and (training_turn or not eligible(e, x)):
            continue
        if codex_pressure.reason(level, p, busy):
            continue
        policy = x.get("profile", {})
        cap = min(
            p.max_kimi_workers or e.cfg.max_parallel_tasks,
            policy.get("max_workers", e.cfg.max_parallel_tasks),
        )
        if (
            pid in serial
            or running[pid] >= cap
            or (running[pid] and not policy.get("parallel", True))
        ):
            continue
        if any(
            k not in state or not dependency_ready(state[k]) for k in x["depends_on"]
        ):
            continue
        rank = (
            -x.get("priority", 0) - int((now - x["created"]) / 60),
            x["created"],
            x["task_id"],
        )
        if pid not in contenders or rank < contenders[pid]:
            contenders[pid] = rank
    if not contenders:
        return None
    # After at most ten priority turns, a ready lower-priority queue wins.
    winner = min(
        contenders,
        key=lambda pid: (turns.get(pid, 0) - profiles[pid].priority, contenders[pid]),
    )
    return contenders[winner][-1], epoch


def eligible(e, t):
    from .admin import identity

    if t.get("provider") == "strata":
        try:
            return str(e.task_project(t).root) == t["root"]
        except (ValueError, OSError, RuntimeError):
            return False
    from . import cloud

    policy = cloud.policy(e, t["project"])
    try:
        return bool(
            policy
            and str(policy.root) == t["root"]
            and (not policy.identity or policy.identity == identity(policy.root))
        )
    except (ValueError, RuntimeError, OSError):
        return False


def gate(e, t):
    """Fingerprint current mandatory checks, including inherited type and global policy."""
    n, p = pf.stored(e, t["project"])
    policy = e.project(t["project"])
    safe = bool(
        p.safe
        or pf.templates()[p.project_type].safe
        or policy.safe_only
        or e.cfg.default_mode == "SAFE"
        or e.options()["mode"] == "SAFE"
        or rule_for(p, t.get("category") or "routine_implementation").risk_level
        == "critical"
    )
    return {
        "version": n,
        "safe": safe,
        "confirm": bool(
            safe
            or t["mode"] == "SAFE"
            or e.cfg.require_user_approval
            or policy.require_user_approval
            or p.require_user_approval
            or t.get("profile", {}).get("approval")
        ),
        "checks": p.review_checks,
        "exclude": policy.exclude,
        "test": policy.test,
    }

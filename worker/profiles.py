"""Validated, declarative profiles. Nothing in a repository can enroll a root."""

import difflib
import json
import re
import time
import tomllib
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field

from .events import public, tag
from .policy import ROOT, Limits, Strict, require
from .toolset import BASELINE

Agent = Literal["codex", "kimi"]
Stage = Literal[
    "DISCOVERY",
    "PLANNING",
    "ACTIVE_DEVELOPMENT",
    "TESTING",
    "REVIEW",
    "RELEASE_PREPARATION",
    "MAINTENANCE",
    "PAUSED",
    "ARCHIVED",
]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,62}$")]
Category = Literal[
    "architecture",
    "complex_implementation",
    "routine_implementation",
    "debugging",
    "reverse_engineering",
    "decompilation",
    "source_analysis",
    "binary_analysis",
    "log_analysis",
    "research",
    "testing",
    "documentation",
    "asset_creation",
    "optimization",
    "security_review",
    "infrastructure",
    "final_review",
    "integration",
]
OWNED = {"architecture", "security_review", "final_review", "integration"}
HIGH = {
    "infrastructure",
    "security_review",
    "binary_analysis",
    "reverse_engineering",
    "decompilation",
}
SKILLS = {
    "debugging": "debug",
    "testing": "write-tests",
    "documentation": "documentation",
    "log_analysis": "log-analyzer",
    "infrastructure": "infra-as-code",
    "source_analysis": "code-review",
    "optimization": "refactor",
    "routine_implementation": "implement-feature",
    "complex_implementation": "implement-feature",
    "security_review": "security-audit",
}
GLOBAL = [
    "kimi-orchestrator",
    "kimi-parallel",
    "kimi-reviewer",
    "kimi-integration",
    "kimi-token-optimizer",
    "project-coordination",
]


class Template(Strict):
    categories: list[Category]
    tools: list[Name]
    checks: list[str]
    review: list[str]
    modules: list[Name]
    safe: bool = False
    preferred: dict[Category, Agent] = Field(default_factory=dict)
    skills: list[Name] = Field(default_factory=list)


class Rule(Strict):
    preferred_agent: Name = "kimi"
    allowed_agents: list[Name] = Field(default_factory=lambda: ["codex", "kimi"])
    fallback_agent: Literal["codex", "auto"] = "auto"
    parallelizable: bool = True
    risk_level: Literal["normal", "critical"] = "normal"
    required_skills: list[Name] = Field(default_factory=list)
    required_tools: list[Name] = Field(default_factory=list)
    required_review: Literal[True] = True


class Guard(Strict):
    mandatory: Literal[True] = True
    reviewer: Literal["codex", "independent"] = "independent"
    require_tests: Literal[True] = True
    isolation_required: Literal[True] = True
    paid_api: Literal[False] = False
    production_access: Literal[False] = False
    allow_push: Literal[False] = False
    allow_deploy: Literal[False] = False
    fallback_agent: Literal["codex", "auto"] = "auto"


class Scope(Strict):
    codex: list[Name] = Field(default_factory=list)
    kimi: list[Name] = Field(default_factory=list)
    shared: list[Name] = Field(default_factory=list)


class SkillPolicy(Strict):
    requires: dict[Name, list[Name]] = Field(default_factory=dict, max_length=64)
    conflicts: dict[Name, list[Name]] = Field(default_factory=dict, max_length=64)
    forbidden: list[Name] = Field(default_factory=list, max_length=64)
    # Optional stricter ceiling for required bundles. Recommendations are
    # always bounded, even when a legacy profile has no explicit ceiling.
    max_bytes: int | None = Field(default=None, ge=1, le=32768)


class Restrictions(Strict):
    max_kimi_workers: int | None = Field(default=None, ge=1, le=8)
    task_timeout_seconds: int | None = Field(default=None, ge=5, le=7200)
    resources: dict[
        Literal["cpu_percent", "memory_mb", "disk_mb", "processes", "snapshot_mb"], int
    ] = Field(default_factory=dict)
    tools: list[Name] | None = None
    require_user_approval: bool = False
    safe: bool = False


class Profile(Restrictions):
    ram_class: Literal["unknown", "normal", "high"] = "unknown"
    semantic_shadow: bool = False
    embedding_profiles: dict[Name, Name] = Field(default_factory=dict, max_length=32)
    allowed_providers: list[Name] | None = None
    forbidden_providers: list[Name] = Field(default_factory=list)
    preferred_providers: list[Name] = Field(default_factory=list)
    role_providers: dict[Name, list[Name]] = Field(default_factory=dict)
    local_only: bool = False
    required_capabilities: list[Name] = Field(default_factory=list)
    min_quality: int = Field(default=1, ge=1, le=3)
    quota_reserve_percent: int = Field(default=0, ge=0, le=100)
    schema_version: Literal[1]
    project_id: Name
    project_type: Name = "generic"
    group: Name | None = None
    component: Name | None = None
    technology_stack: list[Name] = Field(default_factory=list)
    priority: int = Field(default=0, ge=-5, le=5)
    lifecycle_stage: Stage = "DISCOVERY"
    kimi_enabled: bool = True
    codex_role: Name = "lead"
    kimi_role: Name = "developer"
    skills: Scope = Scope()
    skill_policy: SkillPolicy = SkillPolicy()
    routing: dict[Category, Rule] = Field(default_factory=dict)
    security: Guard = Guard()
    knowledge: list[str] = Field(default_factory=list, max_length=32)
    verified_revision: str | None = Field(
        default=None, pattern="^[a-f0-9]{40}(?:[a-f0-9]{24})?$"
    )
    roadmap: list[str] = Field(default_factory=list, max_length=20)
    milestones: list[str] | None = Field(default=None, max_length=20)
    review_checks: list[str] = Field(default_factory=list, max_length=12)


@lru_cache(maxsize=1)
def templates():
    raw = tomllib.loads((ROOT / "worker/templates.toml").read_text())
    return {
        key: Template.model_validate(row)
        for key, row in raw.items()
        if re.fullmatch(r"[a-z0-9_]{1,48}", key)
    }


def parse(text, pid):
    require(
        len(text.encode()) <= 6000 and public_lines(text), "invalid profile content"
    )
    row = tomllib.loads(text)
    require(type(row.get("schema_version")) is int, "schema_version required")
    if row["schema_version"] == 0:
        require("type" in row and "project_type" not in row, "ambiguous migration")
        row["project_type"] = row.pop("type")
        row["schema_version"] = 1
    profile = Profile.model_validate(row)
    require(public_lines(dump(profile)), "unsafe escaped content")
    for value in row.get("security", {}).values():
        require(type(value) in (str, bool), "invalid security type")
    require(
        profile.project_id == pid and profile.project_type in templates(),
        "profile identity or type",
    )
    from .embedding_profiles import ACTIONS, available

    require(
        all(
            key in set(Category.__args__) | set(ACTIONS) | {"search", "context"}
            and value in available(profile.project_type)
            for key, value in profile.embedding_profiles.items()
        ),
        "unavailable embedding profile",
    )
    require(all(len(m) <= 100 for m in profile.milestones or []), "milestone too long")
    for v in [*profile.roadmap, *(profile.milestones or []), *profile.review_checks]:
        require(
            v.strip() == v and v and len(v) <= 120 and v.isprintable(), "invalid label"
        )
    require(
        len(set(profile.milestones or [])) == len(profile.milestones or []),
        "duplicate milestone",
    )
    for name in profile.knowledge:
        from .trees import pathcheck

        pathcheck(name)
        require(name.lower().endswith((".md", ".rst", ".txt")), "documentation only")
    for k, r in profile.routing.items():
        require(
            r.preferred_agent in r.allowed_agents,
            "invalid fallback",
        )
        require(k not in OWNED or r.allowed_agents == ["codex"], "reserved category")
    return profile


def public_lines(text):
    return all(public(line) == line for line in text.splitlines())


def dump(p):
    lines = []

    def segment(key):
        return key if re.fullmatch(r"[a-zA-Z0-9_-]+", key) else json.dumps(key)

    def visit(path, data):
        if path:
            lines.append("[" + ".".join(map(segment, path)) + "]")
        for key, v in data.items():
            if not isinstance(v, dict):
                lines.append(segment(key) + " = " + json.dumps(v, ensure_ascii=False))
        for key, v in data.items():
            if isinstance(v, dict):
                visit([*path, key], v)

    visit([], p.model_dump(exclude_none=True, exclude_unset=True))
    return "\n".join(lines) + "\n"


def stored(e, pid, version=None):
    query = "SELECT version,body FROM profiles WHERE project=?"
    params = (pid,)
    if version is not None:
        query += " AND version=?"
        params += (version,)
    row = e.db.execute(query + " ORDER BY version DESC LIMIT 1", params).fetchone()
    if row:
        return row["version"], parse(row["body"], pid)
    require(version in (None, 0), "unknown revision")
    info = e.db.execute(
        "SELECT info,archived FROM registry WHERE id=?", (pid,)
    ).fetchone()
    stage = (
        "ARCHIVED"
        if info and info["archived"]
        else json.loads(info[0]).get("stage")
        if info
        else None
    )
    return 0, Profile(
        schema_version=1,
        project_id=pid,
        project_type="generic",
        lifecycle_stage=stage if stage in Stage.__args__ else "DISCOVERY",
        milestones=json.loads(info[0]).get("milestones") if info else None,
    )


def effective(e, p, task=None):
    template = templates()[p.project_type]
    c = e.cfg
    from . import cloud

    policy = cloud.policy(e, p.project_id)
    values = {
        "baseline_tools": BASELINE,
        "security": Guard().model_dump(),
        "isolation_backend": c.isolation_backend,
        "network_policy": c.network_policy,
        "default_mode": c.default_mode,
        "model": c.model_preferences[0],
        "test": bool(policy and policy.test),
        "max_kimi_workers": c.max_parallel_tasks,
        "task_timeout_seconds": c.task_timeout,
        "safe": bool(c.default_mode == "SAFE" or (policy and policy.safe_only)),
        "require_user_approval": bool(
            c.require_user_approval or (policy and policy.require_user_approval)
        ),
    }
    values.update(c.resource_limits.model_dump())
    sources = {k: "global.system" for k in values}
    for k in ("model", "default_mode", "test", "safe", "require_user_approval"):
        sources[k] = "global.agent"

    def setval(k, v, source):
        values[k] = v
        sources[k] = source

    if template.safe:
        setval("safe", True, "type")
    setval("tools", template.tools, "type")
    if (
        p.project_type == "generic"
        and policy
        and policy.test
        and policy.test[0] in {x for tpl in templates().values() for x in tpl.tools}
    ):
        setval("tools", [policy.test[0]], "global.agent")
    for k in ("modules", "checks", "review", "categories"):
        setval(k, getattr(template, k), "type")
    for k in (
        "project_id",
        "project_type",
        "ram_class",
        "embedding_profiles",
        "semantic_shadow",
        "priority",
        "lifecycle_stage",
        "group",
        "component",
        "technology_stack",
        "forbidden_providers",
        "preferred_providers",
        "role_providers",
        "local_only",
        "required_capabilities",
        "min_quality",
        "quota_reserve_percent",
        "codex_role",
        "kimi_role",
        "skills",
        "skill_policy",
        "kimi_enabled",
        "routing",
        "knowledge",
        "verified_revision",
        "milestones",
        "roadmap",
        "review_checks",
    ):
        setval(
            k,
            p.model_dump()[k],
            "project" if k in p.model_fields_set else "global.agent",
        )
    grants = set(policy.providers if policy else [])
    if e.cfg.strata.enabled and (
        (policy and policy.strata_readonly)
        or (
            hasattr(e, "providers")
            and e.providers.read("strata-root/" + p.project_id).get("pin")
        )
    ):
        grants.add("strata")
    else:
        grants.discard("strata")
    # Validate the configured ceiling separately from current availability.
    inactive = set()
    if hasattr(e, "providers"):
        from .p100 import pinned

        row = e.providers.read("p100-root/" + p.project_id)
        if row.get("pin"):
            grants.add("p100")
            if not pinned(e, p.project_id):
                inactive.add("p100")
        if row.get("revoked"):
            inactive.add("p100")
        local = e.providers.read("strata-root/" + p.project_id)
        if local.get("revoked"):
            inactive.add("strata")
        elif local.get("pin"):
            from . import strata_access

            try:
                strata_access.access(e, p.project_id)
            except (ValueError, OSError, RuntimeError, KeyError):
                inactive.add("strata")
    if p.allowed_providers is not None:
        require(set(p.allowed_providers) <= grants, "provider grant required")
        grants &= set(p.allowed_providers)
    grants -= inactive
    if not p.kimi_enabled:
        grants.discard("kimi")
    setval(
        "allowed_providers",
        sorted(grants - set(p.forbidden_providers)),
        "project"
        if p.allowed_providers is not None or p.forbidden_providers
        else "global.agent",
    )
    for source, layer in (("project", p), ("task", task)):
        if layer is None:
            continue
        for k in ("task_timeout_seconds", "max_kimi_workers"):
            v = getattr(layer, k)
            if v is not None:
                require(v <= values[k], "resource ceiling exceeded")
                setval(k, v, source)
        if layer.resources:
            Limits.model_validate({**c.resource_limits.model_dump(), **layer.resources})
            for k, v in layer.resources.items():
                require(v <= values[k], "resource ceiling exceeded")
                setval(k, v, source)
        for k in ("safe", "require_user_approval"):
            if k in layer.model_fields_set:
                require(getattr(layer, k) or not values[k], "cannot weaken policy")
                setval(k, getattr(layer, k), source)
        if layer.tools is not None:
            allowed = (
                set(values["tools"])
                if source == "task"
                else {x for tpl in templates().values() for x in tpl.tools}
            )
            require(set(layer.tools) <= allowed, "tool not allowed")
            setval("tools", layer.tools, source)
    from .routing import rule_for

    for cat in Category.__args__:
        setval(
            "routing." + cat,
            rule_for(p, cat).model_dump(),
            "global.system"
            if cat in OWNED
            else "project"
            if cat in p.routing
            else "type"
            if cat in template.preferred
            else "global.agent",
        )
    setval("security", Guard().model_dump(), "global.system")
    from .context import skill_catalog

    setval(
        "enabled_skills",
        skill_catalog(e, p),
        "project" if "skills" in p.model_fields_set else "type",
    )
    return {"values": values, "sources": sources}


def change(e, pid, text, expected, *, commit=False, actor="codex"):
    current, old = stored(e, pid)
    require(current == expected, "stale profile")
    p = parse(text, pid)
    if p.milestones is None and old.milestones:
        p.milestones = old.milestones
    if p.verified_revision and (
        p.verified_revision != old.verified_revision or p.knowledge != old.knowledge
    ):
        from .context import knowledge

        status = knowledge(e, p, validate=True)
        require(
            p.knowledge
            and not status["stale"]
            and not status["missing"]
            and not set(status["invalid"]).intersection(p.knowledge),
            "unverified documentation",
        )
    data = effective(e, p)
    if p.skill_policy.model_fields_set:
        from .context import catalog

        index = catalog(e, p)
        for category, rule in p.routing.items():
            if rule.required_skills:
                choices = [
                    index.bundle(category, rule.required_skills, agent)
                    for agent in ("kimi", "codex")
                    if agent in rule.allowed_agents
                ]
                require(
                    any(not b.blocked and not b.missing for b in choices),
                    "incompatible required skills",
                )
    body = dump(p)
    require(len(body.encode()) <= 6000, "profile too large")
    result = {
        "version": current,
        "diff": "".join(
            difflib.unified_diff(
                dump(old).splitlines(True),
                body.splitlines(True),
                fromfile="current",
                tofile="candidate",
            )
        ),
        "effective": data,
        "toml": body,
    }
    if not commit or not result["diff"]:
        return result
    with e.transaction():
        require(stored(e, pid)[0] == expected, "stale profile")
        require(
            e.db.execute("SELECT 1 FROM registry WHERE id=?", (pid,)).fetchone(),
            "unknown project",
        )
        version = current + 1
        e.db.execute(
            "INSERT INTO profiles VALUES(?,?,?,?,?)",
            (pid, version, body, time.time(), actor),
        )
        info = json.loads(
            e.db.execute("SELECT info FROM registry WHERE id=?", (pid,)).fetchone()[0]
        )
        info["stage"] = p.lifecycle_stage
        if p.milestones is not None:
            info["milestones"] = p.milestones
            # Detach editable planning cards only. Frozen job history is immutable.
            removed = set(old.milestones or []) - set(p.milestones)
            if removed:
                e.db.execute(
                    """
                    UPDATE cards SET body=json_set(body,'$.milestone',NULL,'$.updated',?), version=version+1
                    WHERE project=? AND job_id IS NULL AND json_extract(body,'$.source')='manual'
                    AND json_extract(body,'$.milestone') IN (SELECT value FROM json_each(?))
                """,
                    (time.time(), pid, json.dumps(sorted(removed))),
                )
        e.db.execute(
            "UPDATE registry SET info=?,archived=? WHERE id=?",
            (json.dumps(info), int(p.lifecycle_stage == "ARCHIVED"), pid),
        )
        if p.lifecycle_stage == "ARCHIVED":
            e.db.execute("DELETE FROM memory_vectors WHERE project=?", (pid,))
            e.db.execute("DELETE FROM memory_scans WHERE project=?", (pid,))
        e.emit(
            "PROFILE_UPDATED",
            project=pid,
            source=actor,
            payload={"version": version, "digest": tag(body)},
        )
    e.event.set()
    result["version"] = version
    return result

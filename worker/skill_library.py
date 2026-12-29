"""Owner catalog and project-scoped, on-demand access to the existing Skill graph."""

import asyncio
import math
from typing import Literal, get_args

from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    atlas,
    context,
    embedding_profiles,
    local_order,
    memory,
    profiles,
    registry,
    routing,
    semantic,
    skill_graph,
    skill_pair_metrics,
)
from .events import public
from .policy import Strict, require

PAGE = 8
AGENTS = ("codex", "kimi")


class LibraryRequest(Strict):
    action: Literal["list", "read", "search", "configure", "evaluate", "review"]
    sample: skill_pair_metrics.Sample | None = None
    checked_at: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    project: profiles.Name | None = None
    after: profiles.Name | None = None
    agent: profiles.Agent = "codex"
    category: profiles.Category = "routine_implementation"
    query: str = Field(default="", max_length=240)
    name: profiles.Name | None = None
    digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    enabled: bool | None = None
    mode: Literal["LOCAL", "OFF", "CODEX"] | None = None
    generation: int | None = Field(default=None, ge=0, le=2**53 - 1)


def allowed_agents(e, p):
    return [
        a
        for a in AGENTS
        if (a != "kimi" or p.kimi_enabled)
        and e.providers.data_allowed(
            {"project": p.project_id}, a, client=(a == "codex")
        )
    ]


def check_policy(e):
    if getattr(e, "live_memory_config", False):
        from .policy import load as current

        require(current().model_dump() == e.cfg.model_dump(), "policy changed")


def load(e, pid, *, client=False):
    e.assert_current()
    check_policy(e)
    require(not e.archived(pid) and registry.permit(e, pid), "project unavailable")
    version, p = profiles.stored(e, pid)
    require(p.lifecycle_stage not in ("ARCHIVED", "PAUSED"), "project paused")
    if client:
        require(
            registry.current(e) == pid
            and e.providers.data_allowed({"project": pid}, "codex", client=True),
            "client denied",
        )
    index = context.catalog(e, p)
    require(
        all(
            memory.safe(name) and memory.safe(entry.description)
            for name, entry in index.entries.items()
        ),
        "private metadata",
    )
    return version, p, index


def item(agents, name, entry):
    return {
        "name": name,
        "scope": entry.scope,
        "description": entry.description[:320],
        "bytes": entry.size,
        "digest": entry.digest,
        "origin": entry.origin,
        "agents": [a for a in agents if entry.scope in (a, "shared")],
    }


def project(e, pid):
    empty = {"id": pid, "items": [], "coverage": []}
    try:
        if e.archived(pid):
            return empty | {"status": "ARCHIVED"}
        if not registry.permit(e, pid) or profiles.stored(e, pid)[
            1
        ].lifecycle_stage in ("PAUSED", "ARCHIVED"):
            return empty | {"status": "BLOCKED"}
        _, p, index = load(e, pid)
        categories = []
        agents = allowed_agents(e, p)
        for agent in agents:
            for category in get_args(profiles.Category):
                rule = routing.rule_for(p, category)
                if agent not in rule.allowed_agents:
                    continue
                group = index.bundle(category, rule.required_skills, agent)
                names = [
                    n
                    for n in group.hashes
                    if n not in ("review-feedback", "task-report")
                ]
                status = (
                    "BLOCKED"
                    if group.blocked or group.missing
                    else "COVERED"
                    if names
                    else "GAP"
                )
                categories.append(
                    {
                        "agent": agent,
                        "category": category,
                        "status": status,
                        "skills": names,
                    }
                )
        return empty | {
            "status": "READY",
            "items": [item(agents, n, x) for n, x in sorted(index.entries.items())],
            "coverage": categories,
        }
    except atlas.ERRORS:
        return empty | {"status": "INVALID"}


def review_page(e, pid=None, after=None):
    """Refresh the daily projection without enumerating every project on SSE."""
    from . import skill_duplicates as dup

    snapshot = skill_pair_metrics.current(e) if not pid and not after else None
    return {
        "prefilter": snapshot.summary() if snapshot else None,
        "automation": dup.status(e),
        "pairs": [] if after else dup.visible(e, pid),
    }


def catalog_page(e, pid=None, after=None):

    require(not (pid and after), "ambiguous scope")
    if pid:
        registry_row = e.db.execute(
            "SELECT id FROM registry WHERE id=?", (pid,)
        ).fetchone()
        require(registry_row, "unknown project")
        keys = [pid]
    else:
        keys = [
            r[0]
            for r in e.db.execute(
                "SELECT id FROM registry WHERE id>? ORDER BY id LIMIT ?",
                (after or "", PAGE + 1),
            )
        ]
    return {
        **review_page(e, pid, after),
        "projects": [project(e, k) for k in keys[:PAGE]],
        "next": keys[PAGE - 1] if len(keys) > PAGE else None,
        "global_skills": profiles.GLOBAL,
    }


def permitted(e, p, index, agent, category, extra):
    rule = routing.rule_for(p, category)
    require(
        agent in allowed_agents(e, p) and agent in rule.allowed_agents,
        "agent unavailable",
    )
    required = [*rule.required_skills, *extra]
    group = index.bundle(category, required, agent)
    require(not group.blocked and not group.missing, "incompatible skills")
    return required


def read(e, pid, agent, category, name, digest, *, extra=(), client=False):
    require(not client or agent == "codex", "client scope")
    _, p, index = load(e, pid, client=client)
    required = permitted(e, p, index, agent, category, extra)
    require(
        index.available(name, agent) and index.entries[name].digest == digest,
        "skill changed",
    )
    group, active = context.scoped_bundle(
        e, p, index, category, [*required, name], agent
    )
    require(
        not group.blocked and not group.missing and name in group.hashes,
        "incompatible skill",
    )
    pin = active.digest if active and active.name == name else None
    body = context.verified_text(
        e, p, {name: group.hashes[name]}, agent, category=category, pin=pin
    )[name]
    require(public(body, 16384) == body, "unsafe skill text")
    return {
        "name": name,
        "instructions": body,
        "digest": group.hashes[name],
        "dependencies": skill_graph.closure(p.skill_policy, [name])[:-1],
        "mandatory": list(group.hashes),
        "activated": False,
    }


async def search(
    e, pid, agent, category, query, *, extra=(), client=False, fetch=False
):
    query = query.strip()
    require(
        0 < len(query) <= 240
        and memory.safe(query)
        and (not client or agent == "codex"),
        "invalid skill search",
    )
    version, p, index = load(e, pid, client=client)
    required = permitted(e, p, index, agent, category, extra)

    def verify():
        require(load(e, pid, client=client) == (version, p, index), "catalog changed")

    rows = []
    for row in memory.skill_observations(e, p, client, index=index):
        name = row["skill"]
        if index.available(name, agent):
            bundle = index.bundle(category, [*required, name], agent)
            if not bundle.blocked and not bundle.missing:
                rows.append(row)
    ranked, lexical = semantic.shortlist(rows, query)
    exact = next((x for x in ranked if x["skill"] == query), None)
    scores = {}
    mode = "EXACT" if exact else "TEXT"
    if (
        not exact
        and ranked
        and e.cfg.agent_rag
        and local_order.enabled(e)
        and local_order.present()
        and embedding_profiles.compatible(e)
        and not e.options()["paused"]
    ):
        try:
            async with asyncio.timeout(16):
                pin, _, git, _ = memory.scope(e, pid, client)
                rev = await memory.bounded_read(memory.head, git)
                choice = embedding_profiles.resolve(p, "skills", query, None)
                cached = True
                for pos in range(0, len(ranked), 31):
                    batch = ranked[pos : pos + 31]
                    verify()
                    (q, *docs), hit = await memory.cached_embed(
                        e,
                        pid,
                        pin,
                        rev,
                        query,
                        [{"text": r["text"], "task": "document"} for r in batch],
                        scope=("client:" if client else "panel:") + "library:" + agent,
                        profile=choice,
                        verify=verify,
                    )
                    cached &= hit
                    vec = memory.unpack(q)
                    for row, blob in zip(batch, docs, strict=True):
                        scores[row["skill"]] = math.sumprod(vec, memory.unpack(blob))
                mode = "CACHE" if cached else "NPU"
        except atlas.ERRORS:
            scores.clear()
            mode = "OFFLINE"
    verify()
    matches = []
    for row in ranked:
        name = row["skill"]
        sim = scores.get(name)
        word = lexical(row)
        if exact and row != exact:
            continue
        if not exact and word == 0 and (sim is None or sim < 0.5):
            continue
        score = (
            1 if exact else word if sim is None else 0.45 * word + 0.55 * max(0, sim)
        )
        matches.append(
            item((agent,), name, index.entries[name])
            | {
                "score": round(score, 5),
                "lexical": round(word, 5),
                "cosine": round(sim, 5) if sim is not None else None,
            }
        )
    matches.sort(key=lambda x: (-x["score"], x["name"]))
    result = {"mode": mode, "matches": matches[:6], "activated": False}
    if fetch and matches:
        top = matches[0]
        clear = len(matches) == 1 or top["score"] - matches[1]["score"] >= 0.05
        supported = top["lexical"] >= 0.5 or (top["cosine"] or 0) >= 0.60
        if exact or (clear and supported):
            result["skill"] = read(
                e,
                pid,
                agent,
                category,
                top["name"],
                top["digest"],
                extra=extra,
                client=client,
            )
        else:
            result["ambiguous"] = True
    return result


def mount(app, e, auth, config):
    from . import skill_duplicates as dup

    @app.post("/api/skill-library")
    async def library(body: LibraryRequest, r: Request):
        auth.check(r, True)
        config()
        try:
            if body.action != "configure" and body.model_fields_set & {
                "enabled",
                "mode",
                "generation",
            }:
                raise ValueError("unexpected policy")
            if body.action == "evaluate":
                require(
                    body.model_fields_set == {"action", "checked_at", "sample"}
                    and body.sample is not None
                    and body.checked_at is not None,
                    "evaluation required",
                )
                async with asyncio.timeout(15):
                    result = await skill_pair_metrics.evaluate(
                        e, body.sample, body.checked_at
                    )
            elif body.sample is not None or body.checked_at is not None:
                raise ValueError("unexpected evaluation")
            elif body.action == "review":
                require(
                    body.model_fields_set <= {"action", "project"}
                    and (
                        "project" not in body.model_fields_set
                        or body.project is not None
                    ),
                    "ambiguous scope",
                )
                result = review_page(e, body.project)
            elif body.action == "list":
                result = catalog_page(e, body.project, body.after)
            elif body.action == "configure":
                if body.model_fields_set == {"action", "enabled"}:
                    result = dup.configure(e, body.enabled)
                else:
                    require(
                        body.model_fields_set == {"action", "mode", "generation"}
                        and body.mode is not None
                        and body.generation is not None,
                        "global option",
                    )
                    result = dup.set_mode(e, body.mode, body.generation)
            else:
                require(body.project and not body.after, "project required")
                if body.action == "read":
                    require(body.name and body.digest, "version required")
                    result = read(
                        e,
                        body.project,
                        body.agent,
                        body.category,
                        body.name,
                        body.digest,
                    )
                else:
                    result = await search(
                        e, body.project, body.agent, body.category, body.query
                    )
        except atlas.ERRORS:
            raise HTTPException(409, "Skill scope unavailable or changed") from None
        auth.check(r, True)
        config()
        return result

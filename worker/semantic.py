"""Small, read-only shadow decisions. A similarity never activates a skill or reuses work."""

import asyncio
import math
import time
from collections import Counter
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    atlas,
    context,
    lab_workloads,
    local_order,
    memory,
    profiles,
    routing,
    semantic_backends,
)
from . import embedding_profiles as ep
from .policy import Strict, require
from .query_stats import family
from .semantic_cache import SHADOW_TIMEOUT


class Inspect(Strict):
    full_catalog: bool = False
    action: Literal["status", "profiles", "skills", "tasks", "explain"] = "status"
    query: str = Field(default="", max_length=240)
    category: profiles.Category = "routine_implementation"
    agent: Literal["codex", "kimi"] = "codex"
    limit: int = Field(default=4, ge=1, le=8)
    profile: str | None = Field(default=None, max_length=48)


def statistics(e, pid, pin, rev, p):
    from . import index_versions, semantic_cache, warm_encoder

    counters = [
        dict(row)
        for row in e.db.execute(
            "SELECT profile,calls,hits,computed,collapsed,ms,failed FROM semantic_totals WHERE project=? ORDER BY calls DESC",
            (pid,),
        )
    ]
    total = sum(
        item["computed"] + item["hits"] + item["collapsed"] for item in counters
    )
    hits = sum(item["hits"] for item in counters)
    fresh = ep.compatible(e) and atlas.fresh(e, pid, pin, rev)
    index = None
    if fresh:
        index = dict(
            e.db.execute(
                """SELECT count(*) AS chunks, count(DISTINCT path) AS files,
        count(*) FILTER(WHERE length(vector)=1024) AS vectors FROM rag_units WHERE project=?""",
                (pid,),
            ).fetchone()
        )
        index["vector_bytes"] = index["vectors"] * 1024
    return {
        "model": ep.MANIFEST,
        "generations": index_versions.status(e, pid, pin, rev),
        "space": ep.SPACE,
        "indexes": ep.INDEXES,
        "index": index,
        "runtime": semantic_backends.ENCODER.health(e),
        "warm": warm_encoder.report(e, pid),
        "queue_window": semantic_cache.report(e, pid, pin, rev),
        "capabilities": semantic_backends.ENCODER.capabilities(),
        "utilization": None,
        "profile_count": len(ep.available(p.project_type)),
        "profiles": list(ep.available(p.project_type)),
        "overrides": p.embedding_profiles,
        "observations": [
            dict(row)
            for row in e.db.execute(
                """SELECT event_type AS kind,count(*) AS n FROM events WHERE project_id=? AND source='semantic' AND event_type IN ('SEMANTIC_SHADOW','DUPLICATE_TASK_DETECTED','TASK_PREFLIGHT') GROUP BY event_type""",
                (pid,),
            )
        ],
        "cache": counters,
        "hit_rate": hits / total if total else None,
        "shadow": p.semantic_shadow,
        "pending": sum(
            1
            for r in getattr(e, "semantic_queue", ())
            if r.scope and r.scope[0] == pid and not r.batch
        ),
    }


def label_category(query, category, similarities=()):
    if similarities:
        labels = [
            "testing",
            "documentation",
            "debugging",
            "optimization",
            "routine_implementation",
            "review",
        ]
        order = sorted(
            zip(labels, similarities, strict=True), key=lambda pair: -pair[1]
        )
        margin = order[0][1] - order[1][1]
        if order[0][1] >= 0.5 and margin >= 0.06:
            return {
                "declared": category,
                "suggestion": order[0][0],
                "method": "prototype",
                "score": round(order[0][1], 5),
                "margin": round(margin, 5),
            }

    labels = {
        "tests": "testing",
        "debug": "debugging",
        "performance": "optimization",
        "architecture": "architecture",
        "dependencies": "source_analysis",
    }
    predicted = labels.get(family("search", query))
    return {
        "declared": category,
        "suggestion": predicted,
        "method": "lexical" if predicted else "UNKNOWN",
    }


def candidates(e, pid, p, req, client, task, rev, method):
    require(task is None or req.action == "skills", "use scoped task comparison")
    if req.action == "skills":
        require(
            req.agent != "kimi" or (p.kimi_enabled and not client), "agent unavailable"
        )
        rule = routing.rule_for(p, req.category)
        if req.full_catalog:
            require(
                not client and task is None and req.agent in rule.allowed_agents,
                "agent scope",
            )
        required = set(rule.required_skills)
        if task:
            required.update(task["profile"]["required_skills"])
        index = context.catalog(e, p)
        active = None
        # Hybrid search keeps its original encoder inputs and strategy.
        items = memory.skill_observations(e, p, client, index=index)
        if not req.full_catalog and req.agent in rule.allowed_agents:
            from . import skill_release

            pin = (
                task["profile"].get("skill_versions", {}).get(req.agent)
                if task
                else None
            )
            if not task or pin:
                active = skill_release.resolve(
                    e,
                    p,
                    req.category,
                    req.agent,
                    index,
                    pin=pin,
                    revision=rev,
                    method=method,
                )
            if active:
                index = active.apply(index)
        fixed = index.bundle(req.category, required, req.agent)
        available = [
            r
            for r in items
            if r["kind"] == "skill" and r["scope"] in ("shared", req.agent)
        ]
        return available, fixed, index, active
    return (
        [
            r
            for r in memory.observations(e, pid, p, client)
            if r["kind"] in {"task", "issue", "card"}
        ],
        None,
        None,
        None,
    )


COMPARISON_FIELDS = (
    "repository_id",
    "branch",
    "role",
    "risk",
    "complexity",
    "restrictions",
    "required_tools",
    "required_skills",
    "static_read",
    "shared_scope",
    "scope_policy",
    "feedback",
    "kind",
    "category",
    "criteria",
    "paths",
    "depends_on",
    "mode",
    "profile",
    "base_revision",
    "local_only",
    "required_capabilities",
    "read_contract",
)


def compare_fields(task, other):
    return [k for k in COMPARISON_FIELDS if task.get(k) != other.get(k)]


def check_attempt(e, t):
    active = e.get(t["task_id"])
    require(
        active["status"] == "RUNNING"
        and active["owner"] == t["owner"]
        and active["base_revision"] == t["base_revision"]
        and active["project"] == t["project"]
        and eligible(active)
        and active["task"] == t["task"]
        and not compare_fields(active, t)
        and all(
            active.get(k) == t.get(k)
            for k in ("history_binding", "history_policy", "root", "chat_ref")
        )
        and len(active["attempts"]) == len(t["attempts"])
        and not routing.changed(e, active)
        and e.providers.data_allowed(active, t["owner"])
        and not e.db.execute(
            "SELECT 1 FROM signals WHERE id=?", (t["task_id"],)
        ).fetchone(),
        "attempt ended",
    )


FULL_CATALOG_LIMIT = 256


class Lexicon:
    """Request-local evidence for one authorized projection. Never a persistent index."""

    def __init__(self, rows, *, full=False):
        self.rows = [row for row in rows if memory.safe(row["text"])]
        self.terms = {row["text"]: atlas.keywords(row["text"]) for row in self.rows}
        self.frequency = None
        if full:
            self.prepare_full()

    def prepare_full(self):
        require(len(self.rows) <= FULL_CATALOG_LIMIT, "full skill evaluation too large")
        self.frequency = Counter(
            t for row in self.rows for t in self.terms[row["text"]]
        )

    def shortlist(self, query):
        tokens = atlas.keywords(query)
        scores = {
            text: len(tokens & terms) / math.sqrt(max(1, len(tokens) * len(terms)))
            for text, terms in self.terms.items()
        }

        def lexical(row):
            return scores[row["text"]]

        return sorted(self.rows, key=lambda r: -lexical(r)), lexical

    def rarity(self, query, pool):
        # Only break ties. Sums over shared terms in the authorized catalog,
        # independent of expected labels, filename order and Python hash seed.
        tokens = atlas.keywords(query)
        weights = {
            term: math.log((len(self.rows) + 1) / (self.frequency[term] + 1))
            for term in tokens
        }
        return {
            row["skill"]: math.fsum(
                weights[t] for t in tokens & self.terms[row["text"]]
            )
            for row in pool
        }


def shortlist(rows, query):
    """The same authorized lexical shortlist for live requests and paired replay."""
    return Lexicon(rows).shortlist(query)


def rank(req, pool, lexical, cosine, history, fixed, index, *, catalog=None):
    if catalog is not None:
        require(
            req.action == "skills" and not cosine and index is not None,
            "text-only skill comparison",
        )
        rarity = catalog.rarity(req.query.strip(), pool)
    scored = []
    for i, r in enumerate(pool):
        word = lexical(r)
        sim = cosine.get(i)
        score = word if sim is None else 0.45 * word + 0.55 * max(0, sim)
        exact = catalog is not None and r["skill"] == req.query.strip()
        if not exact and word == 0 and (sim is None or sim < 0.5):
            continue
        item = {
            "lexical": round(word, 5),
            "cosine": round(sim, 5) if sim is not None else None,
            "score": round(score, 5),
        }
        if req.action == "skills":
            if r["skill"] in fixed.hashes:
                continue
            if catalog is not None:
                item.update(exact_id=exact, rarity=rarity[r["skill"]])
            item.update(
                name=r["skill"],
                scope=r["scope"],
                reason="lexical" if sim is None else "hybrid",
            )
        else:
            item.update(
                id=r["task"],
                evidence=history.get(r["task"]) if r["kind"] != "card" else None,
                state=r.get("status"),
                classification="RELATED_TASK",
                differences=["unverified_scope"],
            )
        scored.append(item)
    # For equal similarity only, favor a current verified experience entry.
    if catalog is not None:
        selected = sorted(
            scored,
            key=lambda x: (not x["exact_id"], -x["score"], -x["rarity"], x["name"]),
        )
    else:
        selected = sorted(
            scored,
            key=lambda x: (
                -x["score"],
                not (
                    x.get("evidence")
                    and x["evidence"]["type"] == "experience"
                    and x["evidence"]["freshness"] == "CURRENT"
                ),
            ),
        )
    extra = {}
    if index is not None:
        selected, explanation = index.suggest(fixed, selected, req.limit, req.agent)
        extra["skill_selection"] = explanation
    else:
        selected = selected[: req.limit]
    return selected, extra


async def match(e, pid, p, pin, rev, req, client, task=None):
    query = req.query.strip()
    require(memory.safe(query), "unsafe query")

    async def preflight():
        if req.action == "skills" and not req.full_catalog:
            from . import skill_release

            return await skill_release.preflight(e, pid, req.agent, req.category)
        return None

    method = await preflight()
    rows, fixed, index, active = candidates(e, pid, p, req, client, task, rev, method)
    exposure = None
    if req.action == "skills":
        from . import skill_trial

        exposure = skill_trial.observe(e, pid, query)
    choice = ep.resolve(
        p, "skills" if req.action == "skills" else "related", query, req.profile
    )
    catalog = Lexicon(rows, full=True) if req.full_catalog else None
    rows, lexical = catalog.shortlist(query) if catalog else shortlist(rows, query)
    pool = rows if req.full_catalog else rows[:24]
    cosine = {}
    prototypes = []
    mode = "FULL_TEXT" if req.full_catalog else "TEXT"
    if (
        not req.full_catalog
        and pool
        and ep.compatible(e)
        and local_order.enabled(e)
        and local_order.present()
        and not e.options()["paused"]
    ):
        try:
            async with asyncio.timeout(SHADOW_TIMEOUT if task else 16):
                (q, *docs), hit = await memory.cached_embed(
                    e,
                    pid,
                    pin,
                    rev,
                    query,
                    [{"task": "document", "text": row["text"]} for row in pool]
                    + [
                        {
                            "task": "document",
                            "text": " · ".join(local_order.EXAMPLES[k]),
                        }
                        for k in (
                            "tests",
                            "docs",
                            "bug",
                            "speed",
                            "interface",
                            "review",
                        )
                    ],
                    scope=("shadow:" if task else "client:" if client else "panel:")
                    + req.agent,
                    profile=choice,
                    verify=(lambda: check_attempt(e, task)) if task else None,
                )
            v = memory.unpack(q)
            prototypes = [math.sumprod(v, memory.unpack(b)) for b in docs[len(pool) :]]
            cosine = {
                i: math.sumprod(v, memory.unpack(b))
                for i, b in enumerate(docs[: len(pool)])
            }
            mode = "CACHE" if hit else "NPU"
        except lab_workloads.Busy:
            mode = "BUSY"
        except atlas.ERRORS:
            mode = "OFFLINE"
    history = {}
    if req.action == "tasks" and any(r["kind"] != "card" for r in pool):
        from . import experience

        snap = await experience.async_snapshot(e, pid)
        if snap["current_revision"] == rev:
            for entry in snap["entries"]:
                if entry.get("task_id"):
                    history.setdefault(
                        entry["task_id"],
                        {
                            k: entry[k]
                            for k in ("type", "source", "freshness", "status")
                        },
                    )
    method = await preflight() if active else None
    await atlas.validate(e, pid, pin, rev, client)
    if task:
        check_attempt(e, task)
    again = candidates(e, pid, p, req, client, task, rev, method)
    current_rows = [r for r in again[0] if memory.safe(r["text"])]
    require(
        (sorted(current_rows, key=repr), *again[1:])
        == (sorted(rows, key=repr), fixed, index, active),
        "candidates changed",
    )
    if exposure:
        # Another process can reserve a holdout during the asynchronous lookup.
        skill_trial.mark_reserved(e, *exposure)
    if active and not cosine:
        # Only the lexical arm tested this text. Keep the requested limit and
        # report the independently evaluated depth separately from it.
        revised = [
            row | {"text": active.name + " " + active.entry.description}
            if row["skill"] == active.name
            else row
            for row in rows
        ]
        rows, lexical = shortlist(revised, query)
        pool = rows[:24]
    selected, extra = rank(
        req,
        pool,
        lexical,
        cosine,
        history,
        fixed,
        index,
        catalog=catalog,
    )
    if active and not cosine:
        extra["skill_release"] = {"version": active.version, "evaluated_k": active.k}
    if req.full_catalog:
        excluded = extra["skill_selection"]["excluded"]
        extra["skill_selection"]["excluded_count"] = len(excluded)
        del excluded[24:]
    missing = list(fixed.missing) if fixed else []
    if not missing and not (fixed and fixed.blocked):
        e.emit(
            "SKILL_MATCH_COMPLETED"
            if req.action == "skills"
            else "SEMANTIC_TASK_MATCH",
            project=pid,
            source="semantic",
            payload={
                "category": req.category,
                "candidates": len(selected),
                "mode": mode,
            },
            key=f"match:{pid}:{req.action}:{int(time.time() // 60)}",
        )
    return {
        "mode": mode,
        "profile": choice.id,
        **extra,
        "policy_selected": sorted(fixed.hashes) if fixed else [],
        "missing_required": missing,
        "recommendations": [] if missing else selected,
        "advisory_only": True,
        "examined": len(pool),
        "available": len(rows),
        "category": label_category(query, req.category, prototypes),
    }


async def inspect(e, pid, req, *, client=False):
    from . import folder_index

    require(
        not req.full_catalog or (req.action == "skills" and not client),
        "panel skill comparison only",
    )
    folder_index.key(pid)
    folder = not client and folder_index.available(e, pid)
    storage = folder_index.key(pid) if folder else pid
    if folder:
        require(req.action in ("status", "profiles", "explain"), "local files only")
    pin, p, git, _ = folder_index.source(e, storage, client)
    require(not client or req.agent == "codex", "client scope")
    rev = await memory.bounded_read(memory.head, git)
    await atlas.validate(e, storage, pin, rev, client)
    if req.action == "status":
        report = statistics(e, storage, pin, rev, p)
        if folder:
            report.pop("generations", None)
            report["source_kind"] = "folder"
    elif req.action == "profiles":
        opts = ep.available(p.project_type)
        require(not req.profile or req.profile in opts, "unknown profile")
        report = {
            "profiles": list(opts),
            "selected": ep.resolve(p, req.category, req.query, req.profile).summary(),
        }
    elif req.action == "explain":
        return await memory.search(
            e,
            pid,
            memory.Search(
                query=req.query,
                agent=req.agent,
                embedding_profile=req.profile,
                explain=True,
                limit=req.limit,
            ),
            client=client,
        )
    else:
        report = await match(e, pid, p, pin, rev, req, client)
    return {"project": pid, "revision": rev, **report}


def eligible(t):
    return t["owner"] in ("codex", "kimi") and not any(
        t.get(k)
        for k in (
            "read_contract",
            "order_digest",
            "triage",
            "advisory",
            "static_read",
            "local_only",
        )
    )


def start_shadow(e, t):
    from copy import deepcopy

    t.pop("related_reads", None)
    t.pop("related_snapshot", None)
    if not local_order.enabled(e) or e.closing or not eligible(t):
        return
    pending = getattr(e, "semantic_shadows", {})
    e.semantic_shadows = pending
    pid = t["project"]
    try:
        if not profiles.stored(e, pid)[1].semantic_shadow:
            return
        from .semantic_preflight import check

        check(e, t)
    except atlas.ERRORS:
        return

    if pid in pending or len(pending) >= 2:
        return

    async def run(snapshot):
        try:
            async with asyncio.timeout(40):
                await shadow(e, snapshot, t)
        except atlas.ERRORS:
            return

    pending[pid] = asyncio.create_task(
        run(deepcopy(t)), name="semantic-" + t["task_id"]
    )
    pending[pid].add_done_callback(lambda _: pending.pop(pid, None))


async def shadow(e, t, live):
    """No effect on grants, prompt, a job's lifecycle or its review policy."""
    if not eligible(t):
        return
    pid = t["project"]
    try:
        if not profiles.stored(e, pid)[1].semantic_shadow or not local_order.enabled(e):
            return
        pin, p, git, _ = memory.scope(e, pid, False)
        if await memory.bounded_read(memory.head, git) != t["base_revision"]:
            return
        from . import semantic_preflight

        check_attempt(e, t)
        try:
            await semantic_preflight.enrich(e, t, live, pin, p)
        except atlas.ERRORS:
            pass
        check_attempt(e, t)
        req = Inspect(
            action="skills",
            query=semantic_preflight.query_text(t),
            category=t["category"],
            agent=t["owner"],
            limit=2,
        )
        result = await match(e, pid, p, pin, t["base_revision"], req, False, t)
        from . import skill_evidence

        skill_evidence.shadow(t, live, result)
        e.emit(
            "SEMANTIC_SHADOW",
            t,
            source="semantic",
            payload={
                "action": "skills",
                "mode": result["mode"],
                "candidates": len(result["recommendations"]),
                "possible": 0,
            },
        )
    except atlas.ERRORS:
        return


def mount(app, e, auth, config):
    from . import cache_trial, index_versions, rag_compare, skill_library, skill_trial

    skill_library.mount(app, e, auth, config)
    cache_trial.mount(app, e, auth, config)
    skill_trial.mount(app, e, auth, config)

    index_versions.mount(app, e, auth, config)
    rag_compare.mount(app, e, auth, config)

    @app.post("/api/semantic/{pid}")
    async def report(pid: str, body: Inspect, r: Request):
        auth.check(r, True)
        config()
        try:
            result = await inspect(e, pid, body)
            if body.action == "status" and result.get("source_kind") != "folder":
                from . import index_proposals, rag_shadow

                result["optimization"] = index_proposals.snapshot(
                    e, pid, memory.scope(e, pid, False)[0], result["revision"]
                )

                result["cache_experiment"] = cache_trial.snapshot(
                    e, pid, memory.scope(e, pid, False)[0], result["revision"]
                )
                result["rerank_digest"] = rag_shadow.available(
                    e, pid, result["revision"]
                )
        except atlas.ERRORS:
            raise HTTPException(409, "Unavailable or changed project") from None
        auth.check(r, True)
        return result

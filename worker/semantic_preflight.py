"""Nonblocking task similarity. Observations never change scheduling or prompts."""

import asyncio
import json
import math
import time
from pathlib import Path

from . import (
    admin,
    atlas,
    cloud,
    local_order,
    memory,
    semantic,
    semantic_cache,
    trees,
)
from . import embedding_profiles as ep
from .policy import require

WINDOW = 48
BATCH = 24


def compatible(task, prior):
    return (
        task["task_id"] != prior["task_id"]
        and not prior.get("cleaned")
        and prior["project"] == task["project"]
        and prior.get("root") == task["root"]
        and all(
            prior.get(k) == task.get(k)
            for k in (
                "repository_id",
                "scope_policy",
                "history_binding",
                "history_policy",
                "shared_scope",
            )
        )
        and (
            not task.get("shared_scope")
            or (
                task.get("chat_ref")
                and task["chat_ref"] == prior.get("chat_ref")
                and task.get("paths") == prior.get("paths")
            )
        )
        and prior.get("created", 0) <= task["created"]
        and semantic.eligible(prior)
        and not prior.get("script_name")
    )


def current_scope(pin):
    return (pin[0], pin[1], admin.identity(Path(pin[1])), trees.digest(sorted(pin[4])))


def in_scope(t, scope):
    version, root, binding, policy = scope
    return (
        t["root"] == root
        and t.get("history_binding") == binding
        and t.get("history_policy") == policy
        and (t.get("profile") or {}).get("version") == version
        and (not t.get("shared_scope") or t.get("scope_policy") == policy)
    )


def query_text(t):
    title = t["task"].split("\n", 1)[0]
    return memory.item("task", title)["text"] if memory.safe(title) else ""


def namespace(t):
    return "shadow:tasks-v2:" + t["owner"]


def recent(e, t):
    for (body,) in e.db.execute(
        "SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT ?",
        (t["project"], WINDOW),
    ):
        prior = json.loads(body)
        if compatible(t, prior) and (doc := query_text(prior)):
            yield prior, doc


def lexical(terms, doc):
    tokens = atlas.keywords(doc)
    overlap = len(terms & tokens)
    return overlap, overlap / math.sqrt(max(1, len(tokens) * len(terms)))


def hint(t, prior, word, sim, source):
    overlap, score = word
    same = t["task"] == prior["task"]
    if not same and not (
        overlap >= 2 and score >= 0.65 or sim is not None and sim >= 0.8
    ):
        return None
    diff = semantic.compare_fields(t, prior)
    if not same:
        diff.append("task")
    kind = (
        "STALE_RESULT"
        if "base_revision" in diff or "branch" in diff
        else "RELATED_TASK"
        if diff
        else "POSSIBLE_DUPLICATE"
    )
    return {
        "task_id": prior["task_id"],
        "classification": kind,
        "differences": diff,
        "lexical": round(score, 5),
        "cosine": round(sim, 5) if sim is not None else None,
        "score": round(score if sim is None else 0.45 * score + 0.55 * max(0, sim), 5),
        "source": source,
    }


def stamp(t):
    return trees.digest(
        [
            t.get(k)
            for k in (
                "task_id",
                "task",
                "owner",
                "chat_ref",
                *semantic.COMPARISON_FIELDS,
            )
        ]
        + [len(t["attempts"])]
    )


def attach(t, hints, priors):
    t["related_reads"] = hints
    t["related_snapshot"] = {h["task_id"]: stamp(priors[h["task_id"]]) for h in hints}
    if hints:
        t["related_snapshot"][t["task_id"]] = stamp(t)


def rank(h):
    return h["classification"] != "POSSIBLE_DUPLICATE", -h["score"], h["task_id"]


def allowed(e, t, prior):
    try:
        return e.providers.data_allowed(prior, t["owner"])
    except atlas.ERRORS:
        return False


def check(e, t):
    """Fast path before adapter dispatch. A cache miss never waits on the device."""
    start = time.monotonic()
    pid = t["project"]
    query = query_text(t)
    if not memory.safe(query):
        return
    atlas.check_policy(e)
    semantic.check_attempt(e, t)
    pin, p, _, _ = memory.scope(e, pid, False)
    if not p.semantic_shadow or not in_scope(t, current_scope(pin)):
        return
    choice = ep.resolve(p, "related", query, None)
    space = semantic_cache.vector_namespace(
        pid, namespace(t), t["base_revision"], pin, choice
    )
    q = semantic_cache.peek(e, space, "document", query) if ep.compatible(e) else None
    terms = atlas.keywords(query)
    matches = []
    examined = 0
    for prior, doc in recent(e, t):
        examined += 1
        word = lexical(terms, doc)
        vector = (
            semantic_cache.peek(e, space, "document", doc) if q is not None else None
        )
        sim = math.sumprod(q, vector) if vector is not None else None
        row = hint(t, prior, word, sim, "CACHE" if sim is not None else "TEXT")
        if row:
            matches.append((row, prior))
    hints = []
    for row, prior in sorted(
        matches,
        key=lambda pair: rank(pair[0]),
    ):
        if allowed(e, t, prior):
            hints.append(row)
        if len(hints) == 2:
            break
    e.emit(
        "TASK_PREFLIGHT",
        t,
        source="semantic",
        key=f"preflight:{t['task_id']}:{len(t['attempts'])}",
        payload={
            "examined": examined,
            "matches": len(hints),
            "possible": sum(x["classification"] == "POSSIBLE_DUPLICATE" for x in hints),
            "vectors": sum(x["cosine"] is not None for x in hints),
            "ms": round(1000 * (time.monotonic() - start), 2),
        },
    )
    attach(t, hints, {prior["task_id"]: prior for _, prior in matches})


async def enrich(e, t, live, pin, p):
    """Score only permitted jobs. Publish through the executing owner's next save."""
    pid = t["project"]
    query = query_text(t)
    if not (
        memory.safe(query)
        and ep.compatible(e)
        and local_order.present()
        and in_scope(t, current_scope(pin))
    ):
        return
    terms = atlas.keywords(query)
    pool = []
    for prior, doc in recent(e, t):
        word = lexical(terms, doc)
        pool.append((prior, doc, word))
    initial = {h["task_id"] for h in t.get("related_reads", [])}
    pool.sort(
        key=lambda row: (
            row[0]["task_id"] not in initial,
            row[0]["task"] != t["task"],
            -row[2][1],
        )
    )
    selected = []
    for prior, doc, word in pool:
        if allowed(e, t, prior):
            selected.append((prior, doc, word))
        if len(selected) == BATCH:
            break
    if not selected:
        return

    def verify():
        atlas.check_policy(e)
        semantic.check_attempt(e, t)
        require(
            not e.closing
            and not e.options()["paused"]
            and memory.scope(e, pid, False)[0] == pin,
            "revoked",
        )
        require(
            in_scope(t, current_scope(pin))
            and semantic.eligible(t)
            and live["status"] == "RUNNING"
            and live["owner"] == t["owner"]
            and len(live["attempts"]) == len(t["attempts"])
            and live["task"] == t["task"]
            and not semantic.compare_fields(live, t),
            "attempt changed",
        )
        for prior, _, _ in selected:
            other = e.get(prior["task_id"])
            require(
                compatible(t, other)
                and stamp(other) == stamp(prior)
                and allowed(e, t, other),
                "candidate changed",
            )

    async with asyncio.timeout(semantic_cache.SHADOW_TIMEOUT):
        (q, *docs), hit = await semantic_cache.vectors(
            e,
            pid,
            pin,
            t["base_revision"],
            query,
            [{"task": "document", "text": doc} for _, doc, _ in selected],
            scope=namespace(t),
            profile=ep.resolve(p, "related", query, None),
            verify=verify,
            symmetric=True,
        )
    await atlas.validate(e, pid, pin, t["base_revision"])
    verify()
    mode = "CACHE" if hit else "NPU"
    vector = memory.unpack(q)
    # Do not carry unchecked links across an await. Original hints received
    # priority in the batch, and all selected inputs were verified above.
    matches = {}
    for (prior, _, word), blob in zip(selected, docs, strict=True):
        row = hint(t, prior, word, math.sumprod(vector, memory.unpack(blob)), mode)
        if row:
            matches[prior["task_id"]] = row
    hints = sorted(matches.values(), key=rank)[:2]
    if hints == live.get("related_reads", []):
        return
    attach(live, hints, {prior["task_id"]: prior for prior, _, _ in selected})
    probable = sum(row["classification"] == "POSSIBLE_DUPLICATE" for row in hints)
    e.emit(
        "DUPLICATE_TASK_DETECTED" if probable else "SEMANTIC_SHADOW",
        t,
        source="semantic",
        payload={
            "action": "tasks",
            "mode": mode,
            "candidates": len(hints),
            "possible": probable,
        },
        key=f"semantic-links:{t['task_id']}:{len(t['attempts'])}",
    )


def permissions(e, listing):
    """Private, per-project monitor input. The history reader owns no Engine."""
    grants = {}
    if not (e.cfg.agent_rag and local_order.enabled(e)):
        return grants
    for row in listing:
        if not (
            row.get("semantic_shadow")
            and row["allowed"]
            and row["stage"] not in ("ARCHIVED", "PAUSED")
        ):
            continue
        pid = row["id"]
        try:
            project = cloud.policy(e, pid)
            if project and (project.root / ".git").is_dir():
                grants[pid] = (
                    (
                        row["profile_version"],
                        str(project.root),
                        admin.identity(project.root),
                        trees.digest(sorted(project.exclude)),
                    ),
                    row["providers"],
                )
        except atlas.ERRORS:
            continue
    return grants


def project_views(e, view, grants=None):
    """Never retain links to hidden/deleted tasks in a snapshot."""
    rows = {r["task_id"]: r for r in e.all() if not r.get("cleaned")}
    if grants is None:
        from .profile_api import summary

        grants = permissions(
            e,
            [
                {"id": pid, **summary(e, pid)}
                for pid in {
                    r["project"] for r in rows.values() if r.get("related_reads")
                }
            ],
        )
    result = []
    for item in rows.values():
        projected = view(item, e.cfg)
        if item.get("related_reads"):
            grant = grants.get(item["project"])
            stamps = item.get("related_snapshot", {})
            projected["related_reads"] = [
                h
                for h in item["related_reads"]
                if grant
                and semantic.eligible(item)
                and stamps.get(item["task_id"]) == stamp(item)
                and item["owner"] in grant[1]
                and in_scope(item, grant[0])
                and h["task_id"] in rows
                and compatible(item, rows[h["task_id"]])
                and stamps.get(h["task_id"]) == stamp(rows[h["task_id"]])
            ]
        result.append(projected)
    return result

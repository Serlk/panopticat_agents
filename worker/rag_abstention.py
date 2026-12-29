"""Experimental single-reference rescue. Never used to suppress production results."""

import heapq
import math
import unicodedata
from types import SimpleNamespace

from . import briefing, memory
from .policy import require

METHOD = "positive-cosine-path-margin-v1"
DENOMINATOR = 10
MIN_CONTROLS = DENOMINATOR - 1
MAX_CONTROLS = 19


def independent(cases, controls):
    if not controls:
        return
    require(
        MIN_CONTROLS <= len(controls) <= MAX_CONTROLS
        and any(q.no_answer for q in cases),
        "separate negative controls required",
    )
    queries = [c.query for c in cases] + controls
    normalized = [
        " ".join(unicodedata.normalize("NFKC", q).casefold().split()) for q in queries
    ]
    require(
        all(normalized)
        and len(set(normalized)) == len(queries)
        and all(memory.safe(q) for q in controls),
        "unsafe or overlapping inputs",
    )


def strongest(db, pid, queries, stop):
    # Streaming per-path maxima. Even hundreds of chunks in the same document
    # are one competitor. Keep at most two paths per query plus the current one.
    best = [[] for _ in queries]
    current = None

    def flush():
        for heap, candidate in zip(best, local, strict=True):
            if len(heap) < 2:
                heapq.heappush(heap, candidate)
            else:
                heapq.heappushpop(heap, candidate)

    for path, uid, blob in db.execute(
        """SELECT path,rowid,vector FROM rag_units
            WHERE project=? AND length(vector)=1024 ORDER BY path,seq""",
        (pid,),
    ):
        if stop.is_set():
            raise ValueError("cancelled")
        if path != current:
            if current is not None:
                flush()
            local = [(-math.inf, 0)] * len(queries)
            current = path
        vector = memory.unpack(blob)
        for i, q in enumerate(queries):
            value = math.sumprod(vector, q)
            if value > local[i][0]:
                local[i] = (value, uid)
    if current is not None:
        flush()
    results = []
    for heap in best:
        if len(heap) != 2:
            results.append((0.0, None))
            continue
        (runner_up, _), (first, uid) = heap
        results.append((max(0.0, first) * (first - runner_up), uid))
    return results


def rescue(db, pid, v, distribution, stop):
    score, uid = strongest(db, pid, [v], stop)[0]
    # Conservative upper-tail rank. Include equality, never break ties by path.
    tail = 1 + sum(s >= score for s in distribution)
    if score <= 0 or uid is None or tail * DENOMINATOR > len(distribution) + 1:
        return []
    match = briefing.stored(SimpleNamespace(db=db), pid, ids=[uid])
    require(len(match) == 1, "unknown rescue")
    return [briefing.projection(match[0], "context")]


def summary(cases, runs, count, elapsed):
    base = runs["current"]
    extra = runs["calibrated"]
    out = {
        "method": METHOD,
        "controls": count,
        "alpha": 1 / DENOMINATOR,
        "minimum_rank": 1 / (count + 1),
        "score_ms": elapsed,
        "opportunities": 0,
        "abstained": 0,
        "added_false_hits": 0,
        "recovered": 0,
        "wrong_expansions": 0,
    }
    for case, original, after in zip(cases, base, extra, strict=True):
        if original.ids:
            require(original.ids == after.ids, "baseline changed")
            continue
        out["opportunities"] += 1
        if not after.ids:
            out["abstained"] += 1
        elif case.no_answer:
            out["added_false_hits"] += 1
        elif any(
            memory.sha(path)[:48] == after.ids[0] and grade > 0
            for path, grade in case.relevance.items()
        ):
            out["recovered"] += 1
        else:
            out["wrong_expansions"] += 1
    return out


def transitions(cases, runs):
    """Account for all withdrawals, including changes to wrong positive guesses."""
    result = {
        "prevented_false_hits": 0,
        "lost_relevant": 0,
        "removed_wrong": 0,
        "baseline_answered": 0,
    }
    for case, base, after in zip(cases, runs["current"], runs["guarded"], strict=True):
        require(not after.ids or after.ids == base.ids, "unexpected reorder")
        relevant = {
            memory.sha(path)[:48] for path, grade in case.relevance.items() if grade > 0
        }
        had_hit = bool(relevant.intersection(base.ids))
        result["baseline_answered"] += int(had_hit)
        if not base.ids or after.ids:
            continue
        if case.no_answer:
            result["prevented_false_hits"] += 1
        elif had_hit:
            result["lost_relevant"] += 1
        else:
            result["removed_wrong"] += 1
    return result

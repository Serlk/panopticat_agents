"""Opt-in real NPU smoke/evaluation. Disposable public test fixtures only. No training."""

import argparse
import asyncio
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from worker import atlas, lab_metrics, memory, semantic

from .test_memory import setup
from .test_system import fixture

CASES = (
    ("tire_pressure", "map.py"),
    ("SQLite WAL", "decisions.md"),
    ("Тормозная система", "guide.md"),
    ("braking system", "guide.md"),
)


async def compare(e):
    """Score the same complete, small committed corpus without lexical shortlisting."""
    pin, p, git, game = memory.scope(e, "demo", False)
    rev, rows, partial, _ = memory.repository(
        git, pin[4], game, set(p.knowledge), client=True
    )
    rows = [r for r in rows if r.get("path") and r["kind"] != "commit"]
    assert rows and not partial and len(rows) + len(CASES) <= 32
    batch = [{"task": "document", "text": memory.text_for(row)} for row in rows] + [
        {"task": "query", "text": query} for query, _ in CASES
    ]
    assert all(memory.safe(item["text"]) for item in batch)
    start = time.perf_counter()
    blobs = await memory.leased_embed(
        e,
        batch,
        priority=2,
        guard=lambda: memory.pre_dispatch(e, "demo", pin, rev, False),
    )
    await memory.pre_dispatch(e, "demo", pin, rev, False)
    duration = time.perf_counter() - start
    docs = [memory.unpack(blob) for blob in blobs[: len(rows)]]
    scores = {name: [] for name in ("lexical", "vector", "hybrid", "hybrid_evidence")}
    for (query, source), blob in zip(CASES, blobs[len(rows) :], strict=True):
        q = memory.unpack(blob)
        sims = {i: math.sumprod(q, vec) for i, vec in enumerate(docs)}
        hits = memory.lexical(query, rows)
        parsed = memory.terms(query)
        rank = memory.fusion_rank(rows, hits, sims, parsed.question, "NPU")
        for method, order in [
            ("lexical", memory.fusion_rank(rows, hits, {}, parsed.question, "TEXT")),
            ("vector", sorted(sims, key=sims.get, reverse=True)),
            ("hybrid", rank),
            (
                "hybrid_evidence",
                memory.retrieval.select_evidence(rows, rank, parsed, sims),
            ),
        ]:
            scores[method].append(
                lab_metrics.ranking_metrics(
                    {source: 1}, [rows[i]["path"] for i in order], 3
                )
            )
    print(
        json.dumps(
            {
                "fixed_corpus_chunks": len(rows),
                "batch_ms": round(duration * 1000, 2),
                "comparisons": {
                    name: {
                        k: statistics.mean(row[k] for row in group) for k in group[0]
                    }
                    for name, group in scores.items()
                },
            }
        ),
        flush=True,
    )


async def mixed(e):
    """Check that the next interactive request runs before queued background work."""
    pin, _, git, _ = memory.scope(e, "demo", False)
    rev = memory.head(git)
    results = []
    start = time.perf_counter()

    async def submit(label, priority, size):
        sent = time.perf_counter()
        blobs = await memory.leased_embed(
            e,
            [
                {
                    "task": "document" if priority else "query",
                    "text": f"brakes {j} {label}",
                }
                for j in range(size)
            ],
            priority=priority,
            guard=lambda: memory.pre_dispatch(e, "demo", pin, rev, False),
        )
        assert len(blobs) == size
        results.append(
            {
                "id": label,
                "total_ms": round((time.perf_counter() - sent) * 1000, 2),
                "submitted_ms": round((sent - start) * 1000, 2),
            }
        )

    async with asyncio.TaskGroup() as jobs:
        jobs.create_task(submit("started", 2, 4))
        async with asyncio.timeout(5):
            while not getattr(e, "semantic_running", False):
                await asyncio.sleep(0.001)
        jobs.create_task(submit("waiting", 2, 4))
        jobs.create_task(submit("interactive", 0, 1))
    print(json.dumps({"completion": results}), flush=True)
    assert [r["id"] for r in results] == ["started", "interactive", "waiting"]


async def pilot(*, mixed_only=False):
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        setup(e)
        e.cfg.agent_rag = True
        if mixed_only:
            try:
                await mixed(e)
            finally:
                e.db.close()
            return
        started = time.perf_counter()
        await atlas.refresh(e, "demo")
        duration = time.perf_counter() - started
        count = e.db.execute("SELECT COUNT(*) FROM rag_units").fetchone()[0]
        print(
            json.dumps(
                {
                    "units": count,
                    "parse_ms": round(duration * 1000, 2),
                    "units_per_s": count / duration,
                }
            ),
            flush=True,
        )
        for enabled in (False, True, True):
            metrics = []
            elapsed = []
            modes = []
            for query, source in CASES:
                started = time.perf_counter()
                result = await memory.search(
                    e, "demo", memory.Search(query=query, semantic=enabled, limit=3)
                )
                elapsed.append(round((time.perf_counter() - started) * 1000, 2))
                modes.append(result["mode"])
                metrics.append(
                    lab_metrics.ranking_metrics(
                        {source: 1},
                        [r.get("path", "") for r in result["untrusted_matches"]],
                        3,
                    )
                )
            print(
                json.dumps(
                    {
                        "mode": modes,
                        "ms": elapsed,
                        **{
                            k: statistics.mean(row[k] for row in metrics)
                            for k in metrics[0]
                        },
                    }
                ),
                flush=True,
            )
        for action, q in [
            ("skills", "write tests"),
            ("tasks", "Проверить давление в колёсах"),
            ("tasks", "Проверка давления колёс"),
            ("tasks", "rotate deployment configuration"),
        ]:
            started = time.perf_counter()
            result = await semantic.inspect(
                e,
                "demo",
                semantic.Inspect(
                    action=action, query=q, agent="kimi", category="testing"
                ),
            )
            print(
                json.dumps(
                    {
                        "action": action,
                        "classification": result["category"],
                        "mode": result["mode"],
                        "required_retained": "write-tests" in result["policy_selected"]
                        if action == "skills"
                        else None,
                        "candidates": len(result["recommendations"]),
                        "scores": [r["score"] for r in result["recommendations"]],
                        "ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                ),
                flush=True,
            )
        await compare(e)
        e.db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local-npu", required=True, action="store_true")
    p.add_argument("--mixed-only", action="store_true")
    args = p.parse_args()
    asyncio.run(pilot(mixed_only=args.mixed_only))

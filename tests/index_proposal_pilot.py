"""Explicit hardware experiment on two disposable synthetic Git commits only."""

import argparse
import asyncio
import json
import math
import os
import resource
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import (
    atlas,
    briefing,
    lab_workloads,
    local_order,
    memory,
    rag_compare,
    semantic_backends,
)
from worker import embedding_profiles as ep
from worker import index_versions as iv
from worker.policy import require

from .test_atlas import setup
from .test_file_view import commit
from .test_index_proposals import view
from .test_index_versions import PID, control, live
from .test_system import fixture

# Freeze controls, competitors, missing files and success criterion before encoding.
BASE = {
    "storage.md": "# SQLite backups\nUse the online snapshot API to restore a database after disk failure.",
    "brakes.md": "# Торможение\nСуппорт прижимает колодки к диску и замедляет вращение колеса.",
    "camera.md": "# Photography\nLens aperture and shutter speed determine exposure.",
    "music.md": "# Музыка\nЧастота колебаний струны определяет высоту звука.",
    "lighting.md": "# Studio setup\nReflectors can soften shadows on a portrait.",
    "engine.md": "# Двигатель\nРадиатор охлаждает жидкость мотора встречным потоком воздуха.",
}
GAPS = {
    "bread.md": "# Выпечка\nДрожжи выделяют углекислый газ, поэтому тесто поднимается.",
    "power.md": "# Electrical protection\nA fuse melts to break the circuit when excessive current flows.",
    "telescope.md": "# Astronomy\nAn optical telescope collects light from distant stars with mirrors.",
    "traffic.md": "# Сигнализация\nКрасный сигнал светофора запрещает движение поезда.",
}
QUESTIONS = (
    ("How do I recover SQLite data after a crash?", "storage.md"),
    ("Что останавливает вращающееся колесо?", "brakes.md"),
    ("How does a photographer adjust exposure?", "camera.md"),
    ("Что влияет на высоту музыкального тона?", "music.md"),
    ("Почему увеличивается объём дрожжевого теста?", "bread.md"),
    ("What stops a dangerous electrical overload?", "power.md"),
    ("Каким инструментом наблюдают за далёкими звёздами?", "telescope.md"),
    ("When must a train stop at a signal?", "traffic.md"),
)


def coverage(e):
    return {
        path: (count, n)
        for path, count, n in e.db.execute(
            "SELECT path,count(*),count(vector) FROM rag_units WHERE project=? GROUP BY path",
            (PID,),
        )
    }


async def add(e, docs):
    for path, text in docs.items():
        (e.cwd / path).write_text(text + "\n")
    commit(e.cwd)
    await atlas.refresh(e, PID)
    require(
        not e.db.execute("SELECT 1 FROM rag_files WHERE state!='ready'").fetchone(),
        "incomplete fixture",
    )


def ranks(db, vectors):
    """Independent check of cosine path positions including >5 and absent files."""
    rows = db.execute(
        "SELECT path,original,proposal FROM atlas_variant WHERE project=?", (PID,)
    ).fetchall()
    require(
        all(b and (a == b if a else path in GAPS) for path, a, b in rows),
        "unexpected vector change",
    )
    result = []
    for (_, target), q in zip(QUESTIONS, vectors, strict=True):
        pair = []
        for i in (1, 2):
            scores = {}
            for row in rows:
                if row[i]:
                    scores[row[0]] = max(
                        scores.get(row[0], -2), math.sumprod(q, memory.unpack(row[i]))
                    )
            order = sorted(scores, key=lambda path: (-scores[path], path))
            pair.append(order.index(target) + 1 if target in order else None)
        result.append(pair)
    return result


def materialized(e, vectors, report, arm):
    """Compare the real, materialized index with the earlier read-only simulation."""
    ranks = []
    size = 0
    for (q, target), v in zip(QUESTIONS, vectors, strict=True):
        entries, _ = rag_compare.rank(e.db, PID, q, v, "current", 5)
        ids = [r["path"] for r in entries]
        ranks.append(ids.index(target) + 1 if target in ids else None)
        size += len(briefing.encode(entries).encode())
    score = math.fsum(1 / r for r in ranks if r) / len(ranks)
    require(
        math.isclose(score, report[arm]["mrr"]) and size == report[arm + "_bytes"],
        "replay mismatch",
    )
    return ranks


async def lookup(e):
    """Run the same handler as the trusted MCP client, including cold labels."""
    e.rag_pairs = {}
    positions = []
    size = 0
    start = time.monotonic()
    for q, target in QUESTIONS:
        result = await briefing.lookup(e, PID, q, "context", True, 5)
        require(result["mode"] == "NPU", "incomplete NPU lookup")
        entries = result["untrusted_matches"]
        ids = [r["path"] for r in entries]
        positions.append(ids.index(target) + 1 if target in ids else None)
        size += len(briefing.encode(entries).encode())
    return {
        "ranks": positions,
        "bytes": size,
        "elapsed_ms": round((time.monotonic() - start) * 1000, 2),
        "mrr": math.fsum(1 / r for r in positions if r) / len(positions),
        "recall": sum(bool(r) for r in positions) / len(positions),
    }


async def run_trial(e, rollback, check_lookup=False):
    setup(e)
    e.cfg.agent_rag = True
    for provider in e.providers.adapters:
        e.providers.save("provider/" + provider, enabled=False)
    cases = [{"query": q, "path": p} for q, p in QUESTIONS]
    timings = {}
    calls = []
    queries = []
    start = time.monotonic()
    cpu = time.process_time()

    async def timed(key, task):
        tick = time.monotonic()
        result = await task
        timings[key] = round((time.monotonic() - tick) * 1000, 2)
        return result

    # Instrument the actual authenticated local exchange and validated vectors.
    async def send(payload):
        require(payload["op"] == "memory-v1", "unexpected transport")
        tick = time.monotonic()
        answer = await local_order.exchange(payload)
        calls.append(
            {
                "rows": len(payload["inputs"]),
                "peak_bytes": answer["peak"],
                "ms": round((time.monotonic() - tick) * 1000, 2),
            }
        )
        return answer

    class Measured(semantic_backends.XdnaBackend):
        async def embed_batch(self, inputs, *, space):
            result = await super().embed_batch(inputs, space=space)
            queries.extend(
                memory.unpack(v)
                for i, v in zip(inputs, result, strict=True)
                if i["task"] == "query"
            )
            return result

    require(
        len(QUESTIONS) == len(set(QUESTIONS)) == 8 and len(BASE) >= 6, "bad fixture"
    )
    fixture_id = ep.digest(
        [
            {path: (e.cwd / path).read_text() for path in ("app.py", "test_app.py")},
            BASE,
            GAPS,
            QUESTIONS,
        ]
    )
    await add(e, BASE)
    with patch.object(semantic_backends, "ENCODER", Measured(send)):
        require(await timed("seed", atlas.fill(e, PID)) > 0, "seed failed")
        seed = coverage(e)
        require(
            len(seed) >= 8 and all(m == n for m, n in seed.values()), "partial seed"
        )
        await add(e, GAPS)
        sample = coverage(e)
        require(
            set(sample) == set(seed) | set(GAPS)
            and all(sample[k] == v for k, v in seed.items())
            and all(sample[k][1] == 0 for k in GAPS),
            "unexpected coverage",
        )
        baseline = live(e)
        parent = iv.alias(e.db, PID)[1]
        await control(e, "propose", proposal=view(e)["token"])
        ident = view(e)["draft"]
        await control(e, "plan", proposal=ident, cases=cases)
        await control(e, "extend", proposal=ident)
        for i in range(4):
            if iv.trial(e.db, PID)["state"] != "BUILDING":
                break
            require(
                await timed(f"fill_{i}", atlas.fill(e, PID)) > 0,
                "candidate not available",
            )
        require(iv.trial(e.db, PID)["state"] == "READY", "incomplete candidate")
        await timed("evaluate", control(e, "evaluate", cases=cases))
        require(
            live(e) == baseline and iv.alias(e.db, PID)[1] == parent,
            "active index changed",
        )
        report = json.loads(iv.trial(e.db, PID)["assessment"])
        measured = ranks(e.db, queries)
        for i, key in enumerate(("baseline", "candidate")):
            mrr = math.fsum(
                1 / p[i] if p[i] and p[i] <= 5 else 0 for p in measured
            ) / len(measured)
            require(math.isclose(mrr, report[key]["mrr"]), "unexpected MRR")
        top_one = all(r[1] == 1 for r in measured[4:])
        outcome = view(e)["items"][0]["stage"]
        require(
            outcome == ("VALIDATED" if report["improved"] else "REJECTED"),
            "inconsistent decision",
        )
        stored = {"baseline": materialized(e, queries, report["packed"], "baseline")}
        actual = {}
        if check_lookup:
            actual["baseline"] = await lookup(e)
        restored = False
        if rollback and report["improved"] and top_one:
            await timed("activate", control(e, "activate"))
            require(all(n == m for n, m in coverage(e).values()), "switch failed")
            stored["candidate"] = materialized(
                e, queries[: len(QUESTIONS)], report["packed"], "candidate"
            )
            if check_lookup:
                actual["candidate"] = await lookup(e)
            await timed("rollback", control(e, "rollback"))
            require(
                live(e) == baseline and iv.alias(e.db, PID)[1] == parent,
                "rollback failed",
            )
            restored = True
    require(
        not e.db.execute("SELECT 1 FROM lab_workloads").fetchone() and not e.all(),
        "unexpected work",
    )
    report["packed"].pop("layout", None)
    return {
        "origin": "synthetic-two-commits-v1",
        "fixture": fixture_id,
        "materialized_ranks": stored,
        "lookup": actual,
        "encoder": {
            k: ep.MANIFEST[k] for k in ("id", "version", "backend", "projection")
        },
        "files": len(sample),
        "units": len(baseline),
        "seed_vectors": sum(v is not None for _, v in baseline),
        "rank_pairs": measured,
        "stage": outcome,
        "gap_top_one": top_one,
        "rollback_verified": restored,
        "metrics": {k: v for k, v in report.items() if k != "case_digest"},
        "calls": calls,
        "elapsed_ms": timings,
        "wall_ms": round((time.monotonic() - start) * 1000, 2),
        "client_cpu_ms": round((time.process_time() - cpu) * 1000, 2),
        "client_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "npu_utilization": None,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", action="store_true", required=True)
    parser.add_argument("--exercise-rollback", action="store_true")
    parser.add_argument(
        "--lookup",
        action="store_true",
        help="also run up to sixteen individual local context lookups",
    )
    args = parser.parse_args()
    require(
        args.local_npu
        and os.environ.get("TEST_ISOLATION") == "1"
        and local_order.present()
        and await lab_workloads.inactive("panopticat-npu.service", system=True),
        "idle test window required",
    )
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            print(
                json.dumps(
                    await run_trial(e, args.exercise_rollback, args.lookup),
                    allow_nan=False,
                )
            )
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

"""Pilot B: reorder real HEAD search matches, never answer or train."""

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

from . import (
    atlas,
    embedding_profiles,
    index_versions,
    lab_metrics,
    lab_pilots,
    lab_release,
    lab_requests,
    memory,
)
from . import lab_registry as reg
from .policy import require
from .store import Store

PROTOCOL = "launcher-head-rerank-v1"
LIMIT = 20


def benchmark(revision):
    """Same descriptor for an independent dataset preparer and the local evaluator."""
    features = [
        "question",
        "semantic",
        "lexical_present",
        "lexical_or_zero",
        "vector_present",
        "cosine_or_zero",
        "suggestion_present",
        "raw-no-extras",
        "binary-relevant-file",
    ]
    config = [
        PROTOCOL,
        LIMIT,
        memory.MAX_ROWS,
        memory.BATCH,
        embedding_profiles.SPACE,
        sqlite3.sqlite_version,
        lab_pilots.stamp(),
        *lab_pilots.scoring_sources(
            (
                memory.retrieve,
                memory.relevance,
                memory.lexical,
                memory.shortlist,
                memory.text_for,
                memory.terms,
                memory.semantic_backends.rerank,
                embedding_profiles.resolve,
                shortlist,
                order,
            )
        ),
    ]
    return reg.Benchmark(
        target="fusion_relevance",
        revision=revision,
        features_sha256=reg.sha(reg.encode(features)),
        configuration_sha256=reg.sha(reg.encode(config)),
    ).model_dump()


def shortlist(rows, question, contract):
    candidates = []
    for row in rows:
        signals = row["evidence"]
        candidates.append(
            {
                "lexical": signals["lexical"],
                "cosine": signals["cosine"],
                "suggestion": "suggestion" in row,
                "extra": [],
            }
        )
    return reg.encode(
        {
            "benchmark": contract,
            "question": question,
            "semantic": True,
            "candidates": candidates,
        }
    )


def memory_snapshot(root, pid):
    from . import rag_compare as rc

    with rc.snapshot(root) as db:
        data = {}
        digest = hashlib.sha256()
        for key, blob in db.execute(
            """SELECT substr(digest,1,65),substr(vector,1,1025)
            FROM memory_vectors WHERE project=? ORDER BY digest LIMIT ?""",
            (pid, memory.MAX_ROWS * 2 + 1),
        ):
            require(
                len(data) < memory.MAX_ROWS * 2 and len(key) == 64 and key not in data,
                "invalid cache",
            )
            memory.unpack(blob)
            digest.update(key.encode("ascii"))
            digest.update(blob)
            data[key] = blob
        return digest.hexdigest(), data


def order(scores):
    # Score ties must preserve the actually displayed order, which can differ
    # from pure fusion after profile and evidence preferences.
    return sorted(range(len(scores)), key=lambda idx: -scores[idx])


def available(e, pid, revision):
    """Metadata hint for the control UI only. Admission still verifies the signature."""
    try:
        _, model, train, *_ = lab_release.evidence(e, pid, "rerank")
        if model["parameters"] == 8 and train["benchmark"] == benchmark(revision):
            return model["digest"]
    except atlas.ERRORS:
        pass
    return None


def admit(cfg, pid, contract):
    reader = Store(cfg, read_only=True)
    with closing(reader.db), lab_release.snapshot(reader):
        original = lab_release.evidence(reader, pid, "rerank")
        _, model, train, *_ = original
        require(
            model["parameters"] == 8 and train["benchmark"] == contract,
            "incompatible retrieval features",
        )
        lab_release.verify(reader, pid, model)
        return original


def predict(cfg, pid, original, raw):
    reader = Store(cfg, read_only=True)
    with closing(reader.db):
        with lab_release.snapshot(reader):
            require(
                lab_release.evidence(reader, pid, "rerank") == original, "model changed"
            )
        start = time.thread_time_ns()
        data = lab_requests.run(
            reader, pid, "rerank", raw, record=False, expected=original
        )
        return json.loads(data), (time.thread_time_ns() - start) / 1e6


def verify_model(cfg, pid, original):
    reader = Store(cfg, read_only=True)
    with closing(reader.db):
        lab_release.recheck(reader, pid, "rerank", original)


def ranking(rows, order):
    # Keep one position per displayed excerpt. Duplicate paths cost a slot
    # and receive no extra credit in the common evaluation library.
    return lab_metrics.Ranking(
        ids=[memory.sha(rows[i]["path"])[:48] for i in order],
    )


def validate(op):
    from . import rag_compare as rc
    from . import rag_rerank_trial as rules

    require(not (op.context_budget or op.calibration), "incompatible inputs")
    rc.validate_queries(op)
    parsed = [memory.terms(case.query.strip()) for case in op.cases]
    require(
        not any(q.inventory or q.count for q in parsed), "structured answers excluded"
    )
    if op.trial:
        require(
            sum(not q.no_answer for q in op.cases)
            >= rules.conditions()["minimum_positives"],
            "insufficient cases",
        )
    return parsed


def source(snapshot, cache_hash):
    return reg.sha(reg.encode([snapshot, cache_hash]))


def binding(original, agent_rag):
    model = original[1]
    return {
        "model_digest": model["digest"],
        "model_version": model["version"],
        "benchmark": original[2]["benchmark"],
        "limit": LIMIT,
        "agent_rag": agent_rag,
        "admission": reg.sha(reg.encode(original)),
    }


def check_admission(e, pid, pilot):
    # The signed blobs and the local reviewer are not covered by data_version.
    # No await between this bounded check and the durable state transition.
    require(e.db.in_transaction, "transaction required")
    current = lab_release.evidence(e, pid, "rerank")
    require(binding(current, e.cfg.agent_rag) == pilot, "changed admission")
    lab_release.verify(e, pid, current[1])
    require(
        time.time() < min(current[2]["expires"], current[3]["expires"]), "expired grant"
    )


async def prepare(e, pid, op, state):
    validate(op)
    original = await memory.bounded_read(admit, e.cfg, pid, benchmark(op.revision))
    require(original[1]["digest"] == op.rerank_digest, "model changed")
    cache_hash, _ = await memory.bounded_read(memory_snapshot, e.root, pid)
    return {
        "protocol": PROTOCOL,
        "snapshot": source(state["snapshot"], cache_hash),
        "pilot": binding(original, e.cfg.agent_rag),
    }


async def compare(e, pid, op, authorize, *, registered=None):
    from . import rag_compare as rc
    from . import rag_rerank_trial as rules

    started = time.monotonic()
    require(op.archive == bool(registered) == bool(op.trial), "registration required")
    parsed = validate(op)
    pin = memory.scope(e, pid, False)[0]
    contract = benchmark(op.revision)
    authorize()
    original = await memory.bounded_read(admit, e.cfg, pid, contract)
    model = original[1]
    require(model["digest"] == op.rerank_digest, "model changed")

    def current():
        authorize()
        e.assert_current()
        index_versions.binding(e, pid, pin, op.revision)
        require(
            atlas.epoch(e, pid) == op.epoch
            and memory.scope(e, pid, False)[0] == pin
            and (not registered or registered["pilot"]["agent_rag"] == e.cfg.agent_rag)
            and lab_release.evidence(e, pid, "rerank") == original,
            "changed admission",
        )

    async def guard(actual_pin=pin, actual_revision=op.revision):
        require((actual_pin, actual_revision) == (pin, op.revision), "changed source")
        await memory.pre_dispatch(e, pid, pin, op.revision, False)
        current()

    await guard()
    state = await memory.bounded_read(rc.verify, e.root, pid, pin, op)
    cache_hash, vectors = await memory.bounded_read(memory_snapshot, e.root, pid)
    snapshot = source(state["snapshot"], cache_hash)
    if registered:
        require(
            registered["snapshot"] == snapshot
            and registered["fts"] == state["fts"]
            and registered["pilot"] == binding(original, e.cfg.agent_rag),
            "rerank trial changed",
        )
    evaluation = SimpleNamespace(guard=guard, vectors=vectors)
    comparisons, captured = [], []
    search_ms, prediction_ms, cpu_ms, overhead_ms = [], [], [], []
    empty = limited = capped = controls = false_hits = changed = multi = 0
    for i, (q, query) in enumerate(zip(op.cases, parsed, strict=True)):
        await guard()
        before = time.monotonic()
        req = memory.Search(query=q.query.strip(), explain=True, limit=LIMIT)
        report = await memory.retrieve(
            e,
            pid,
            req,
            req.query,
            client=False,
            background=False,
            launcher=True,
            auto=False,
            evaluation=evaluation,
        )
        search_ms.append((time.monotonic() - before) * 1000)
        require(
            report["revision"] == op.revision
            and report["mode"] == "NPU"
            and not report["local_source"]
            and not report.get("answer", {}).get("citations"),
            "unavailable or structured search",
        )
        rows = report["untrusted_matches"]
        limited += report["limited"]
        capped += len(rows) == LIMIT
        baseline = ranking(rows, range(len(rows)))
        candidate = baseline
        if rows:
            reorder_start = time.monotonic()
            raw = shortlist(rows, query.question, contract)
            await guard()
            before = time.monotonic()
            result, elapsed = await memory.bounded_read(
                predict, e.cfg, pid, original, raw
            )
            prediction_ms.append((time.monotonic() - before) * 1000)
            cpu_ms.append(elapsed)
            require(
                result["digest"] == model["digest"]
                and result["model"] == model["id"]
                and len(result["scores"]) == len(rows),
                "wrong result",
            )
            candidate = ranking(rows, order(result["scores"]))
            overhead_ms.append((time.monotonic() - reorder_start) * 1000)
            multi += len(set(baseline.ids)) > 1
            changed += baseline.ids != candidate.ids
        else:
            empty += 1
        captured.append(
            [
                baseline.ids,
                candidate.ids,
                reg.sha(raw) if rows else None,
                report["embedding"]["profile"],
            ]
        )
        if q.no_answer:
            controls += 1
            false_hits += bool(rows)
        else:
            comparisons.append(
                lab_metrics.EvaluationCase(
                    id=str(i),
                    relevance={
                        memory.sha(path)[:48]: g for path, g in q.relevance.items()
                    },
                    baseline=baseline,
                    candidate=candidate,
                )
            )
    config = reg.sha(reg.encode([contract, snapshot, op.k]))
    pair = lab_metrics.compare_rankings(
        comparisons,
        lab_metrics.Strategy(id="launcher", config_sha256=config),
        lab_metrics.Strategy(
            id="rerank", config_sha256=reg.sha(reg.encode([config, model["digest"]]))
        ),
        op.k,
    )
    summary = {
        **state,
        "snapshot": snapshot,
        "protocol": PROTOCOL,
        "revision": op.revision,
        "epoch": op.epoch,
        "cases": len(op.cases),
        "controls": controls,
        "positives": len(comparisons),
        "k": op.k,
        "limit": LIMIT,
        "capped": capped,
        "limited": limited,
        "empty": empty,
        "multiple_files": multi,
        "changed": changed,
        "false_hits": false_hits,
        "case_digest": rc.labels(op),
        "ranking_digest": reg.sha(reg.encode(captured)),
        "model_digest": model["digest"],
        "benchmark": contract,
        "search_ms": lab_metrics.distribution(search_ms),
        "overhead_ms": lab_metrics.distribution(overhead_ms),
        "coverage": rules.coverage(comparisons, op.k),
        "prediction_ms": lab_metrics.distribution(prediction_ms),
        "prediction_thread_cpu_ms": lab_metrics.distribution(cpu_ms),
        "baseline": pair["baseline"],
        "candidate": pair["candidate"],
        "delta": pair["paired_delta"],
    }
    require(
        await memory.bounded_read(rc.verify, e.root, pid, pin, op) == state,
        "index changed",
    )
    require(
        (await memory.bounded_read(memory_snapshot, e.root, pid))[0] == cache_hash,
        "cache changed",
    )
    await memory.bounded_read(verify_model, e.cfg, pid, original)
    await guard()
    return summary | {"total_ms": (time.monotonic() - started) * 1000}, original


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Print the Pilot B benchmark contract for a Git revision."
    )
    parser.add_argument("revision")
    print(json.dumps(benchmark(parser.parse_args().revision), indent=2))

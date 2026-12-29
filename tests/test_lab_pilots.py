"""Fixed arithmetic fixtures. Never used as training material outside these tests."""

from unittest.mock import patch

import pytest
from worker import (
    lab_api,
    lab_backup,
    lab_jobs,
    lab_pilots,
    lab_release,
    memory,
    routing,
)
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_registry import manifest
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

CATEGORY = {
    "revision": "a" * 40,
    "target": "research",
    "features_sha256": "b" * 64,
    "configuration_sha256": "c" * 64,
}
FUSION = CATEGORY | {"target": "fusion_relevance"}


def test_production_baseline():
    assert [routing.default_category(k) for k in lab_pilots.KINDS] == [
        "routine_implementation",
        "source_analysis",
        "source_analysis",
        "research",
    ]
    flags = [{}, {"suggestion": True}, {}, {}, {}]
    hits = {0: 1, 1: 1, 2: 0, 3: -1}
    vectors = {0: 0.5, 1: 0.5, 4: 0.34}
    assert memory.fusion_rank(flags, hits, vectors, True, "CACHE") == [1, 0, 2, 3]
    assert memory.fusion_rank(flags, hits, {}, True, "TEXT") == [0, 1, 2, 3]
    assert memory.fusion_rank([{}, {}], {1: 1}, {0: 0.35}, True, "NPU") == [0, 1]


def rank_rows(n, *, reverse=False):
    for i in range(n):
        for j in [1, -1] if reverse else [-1, 1]:
            yield [
                "test",
                str(i),
                [1, 1, 1, 1, 1, 0.6 if j > 0 else 0.7, 0, i + 5, j],
                int(j > 0),
            ]


def test_replay_preserves_eligibility_and_ties():
    w = [0.0] * 8 + [1.0, 0.0]
    for reverse in (True, False):
        rows = list(rank_rows(30, reverse=reverse))
        result = lab_pilots.compare(rows, "rerank", "fusion_relevance", w, None)
        assert result["baseline"]["ndcg_at_5"] == pytest.approx(0.63092975357)
        assert result["candidate"]["ndcg_at_5"] == 1
        assert result["status"] == "PASSED"
        tied = lab_pilots.compare(rows, "rerank", "fusion_relevance", [0.0] * 10, None)
        assert (
            tied["status"] == "NOT_IMPROVED" and tied["candidate"] == tied["baseline"]
        )
        same = lab_pilots.compare(rows, "rerank", "fusion_relevance", w, w)
        assert same["reason"] == "incumbent_not_beaten"
    assert (
        lab_pilots.compare(list(rank_rows(29)), "rerank", "fusion_relevance", w, None)[
            "status"
        ]
        == "INCONCLUSIVE"
    )
    for idx, val in [(1, 0), (2, 0), (4, 0), (5, 5), (6, 2)]:
        rows = list(rank_rows(1))
        rows[0][2][idx] = val
        with pytest.raises(ValueError):
            lab_pilots.validate(reg.Benchmark.model_validate(FUSION), "rerank", rows)


def test_wrong_contract_is_quarantined(e):
    e.register(e.cwd, "demo")
    raw = reg.encode({"split": "test", "group": "x", "x": [0, 0, 0, 0], "y": 1})
    data = reg.ingest(e, manifest(raw, purposes=["evaluate"], benchmark=CATEGORY), raw)
    assert data["status"] == "QUARANTINED"


async def train_reranker(e, *, serve=True):
    e.register(e.cwd, "demo")
    raw = b"\n".join(
        reg.encode(
            {
                "split": s,
                "group": s,
                "x": [1, 1, 1, 1, 1, 0.6, 0, i, j * 5],
                "y": int(j > 0),
            }
        )
        for i, s in enumerate(("train", "validation", "test"))
        for j in (-1, 1)
    )
    grant = ["train", "evaluate"] + (["serve"] if serve else [])
    data = reg.ingest(
        e,
        manifest(raw, id="ranker", method="rerank", benchmark=FUSION, purposes=grant),
        raw,
    )
    j = lab_jobs.launch(
        e,
        "demo",
        lab_jobs.Start(
            action="start",
            dataset="ranker",
            version=1,
            digest=data["digest"],
            method="rerank",
            epochs=2,
            seed=5,
            confirmed=True,
            request_id="d" * 32,
        ),
    )
    await e.schedule(j)
    assert lab_jobs.get(e, j)["status"] == "COMPLETED"
    return j


def holdout(e, n, identifier="reference", contract=FUSION):
    raw = b"\n".join(
        reg.encode({"split": s, "group": g, "x": x, "y": y})
        for s, g, x, y in rank_rows(n)
    )
    return reg.ingest(
        e,
        manifest(
            raw,
            id=identifier,
            method="rerank",
            benchmark=contract,
            purposes=["evaluate"],
        ),
        raw,
    )


@host
@run
async def test_numeric_only_replay(e):
    j = await train_reranker(e, serve=False)
    ns = reg.scope(e, "demo")
    holdout(e, 5, "tiny")
    one = lab_release.evaluate(e, "demo", j, "tiny", 1)
    assert one["status"] == "INCONCLUSIVE" and one == lab_release.evaluate(
        e, "demo", j, "tiny", 1
    )
    holdout(e, 30, "mismatch", FUSION | {"revision": "f" * 40})
    with pytest.raises(ValueError):
        lab_release.evaluate(e, "demo", j, "mismatch", 1)
    data = holdout(e, 30)
    with (
        patch.object(memory, "embed", side_effect=AssertionError),
        patch.object(memory, "retrieve", side_effect=AssertionError),
    ):
        report = lab_release.evaluate(e, "demo", j, "reference", 1)
    assert report["status"] == "PASSED"
    assert reg.fetch(e, ns, "model", j, 1)["status"] == "CANDIDATE"
    assert lab_api.view(e, "demo")["comparisons"][0]["id"] == report["id"]
    assert "benchmark" not in lab_api.view(e, "demo")["comparisons"][0]
    # Simulate withdrawal after reads on an idempotent evaluation.
    load = lab_release.inputs

    def revoked(*args):
        rows = load(*args)
        if not e.db.in_transaction:
            reg.revoke(e, "demo", "reference", 1, data["digest"])
        return rows

    with (
        patch.object(lab_release, "inputs", side_effect=revoked),
        pytest.raises(ValueError, match="inputs changed"),
    ):
        lab_release.evaluate(e, "demo", j, "reference", 1)
    result = lab_api.view(e, "demo")["comparisons"][0]
    assert result["status"] == "BLOCKED" and not result["candidate"]


@host
@run
async def test_snapshot_restore_and_corruption(e):
    j = await train_reranker(e)
    holdout(e, 30)
    ns = reg.scope(e, "demo")
    report = lab_release.evaluate(e, "demo", j, "reference", 1)
    m = reg.fetch(e, ns, "model", j, 1)
    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "other")}), e.cwd
    )
    e.db.backup(other.db)
    lab_backup.verify(e, other.root)
    lab_backup.restrict_restored(e, other)
    with pytest.raises(ValueError, match="holdout already exposed"):
        lab_release.evaluate(other, "demo", j, "reference", 1)
    assert reg.fetch(other, ns, "model", j, 1)["status"] == "CANDIDATE"
    other.db.close()
    with (
        patch.object(lab_pilots, "MIN_GROUPS", 31),
        pytest.raises(ValueError, match="stale paired"),
    ):
        lab_release.transition(e, "demo", j, "shadow", m["digest"])
    reg.path_for(e.root, ns, report["digest"]).write_bytes(b"{}")
    with pytest.raises(ValueError):
        lab_release.transition(e, "demo", j, "shadow", m["digest"])


def test_float_tolerance_matches_vector_decoder():
    import math
    import struct

    v = memory.unpack(struct.pack("<256f", 1.00008, *([0.0] * 255)))
    signal = math.sumprod(v, v)
    assert signal > 1
    rows = list(rank_rows(1))
    rows[0][2][5] = signal
    lab_pilots.validate(reg.Benchmark.model_validate(FUSION), "rerank", rows)
    rows[0][2][5] = 1.01
    with pytest.raises(ValueError):
        lab_pilots.validate(reg.Benchmark.model_validate(FUSION), "rerank", rows)

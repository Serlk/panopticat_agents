"""Mechanical feature vectors in temporary stores. No production model or data."""

from unittest.mock import patch

import pytest

from worker import lab_api, lab_extract, lab_jobs, lab_release
from worker import lab_registry as reg

from .test_lab_registry import manifest
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

CONTRACT = {
    "revision": "a" * 40,
    "target": "context_extract",
    "features_sha256": "b" * 64,
    "configuration_sha256": "c" * 64,
}


def sample(n, train=False):
    for i in range(n):
        split = ("train", "validation", "test")[i] if train else "test"
        for k in range(5):
            yield (
                split,
                (split if train else "sample") + str(i),
                [int(j == k % 4) for j in range(4)]
                + [((i + 1) * 8 + k + (3 if train else 0)) / 1000, 5 if k < 3 else -5],
                int(k < 4),
            )


def ingest(e, rows, key, *, purposes=None, contract=CONTRACT):
    raw = b"\n".join(
        reg.encode({"split": s, "group": g, "x": x, "y": y}) for s, g, x, y in rows
    )
    return reg.ingest(
        e,
        manifest(raw, id=key, benchmark=contract, purposes=purposes or ["evaluate"]),
        raw,
    )


def test_paired_coverage():
    w = [0] * 5 + [1, 0]
    rows = list(sample(30))
    report = lab_extract.compare(rows, w)
    assert report["status"] == "PASSED"
    assert report["candidate"]["constraint_recall"] == 1
    assert report["candidate"]["context_bytes"] == sum(
        (i + 1) * 8 + k for i in range(30) for k in range(4)
    )
    assert report["candidate"]["context_bytes"] < report["baseline"]["context_bytes"]
    assert lab_extract.compare(rows[:-5], w)["status"] == "INCONCLUSIVE"
    assert lab_extract.compare(rows, [0] * 7)["reason"] == "no_reduction"
    for i, k in enumerate(lab_extract.KINDS[:3]):
        broken = list(sample(30))
        broken[i][2][5] = -1
        check = lab_extract.compare(broken, w)
        assert check["reason"] == "evidence_lost"
        assert check["candidate"][k + "_recall"] == 29 / 30
        assert check["candidate"]["incomplete_groups"] == 1
    partial = lab_extract.compare([r for r in rows if not r[2][1]], w)
    assert "reference_recall" not in partial["candidate"]
    assert partial["status"] == "INCONCLUSIVE"


def test_quarantine(e):
    e.register(e.cwd, "demo")
    rows = list(sample(2))
    for k, value in enumerate((0, 1.5 / 1000, 66)):
        group = list(sample(2))
        group[0][2][4] = value
        assert ingest(e, group, "length" + str(k))["status"] == "QUARANTINED"
    assert ingest(e, rows + rows, "ambiguous")["status"] == "QUARANTINED"
    assert (
        ingest(e, rows, "serving", purposes=["evaluate", "serve"])["status"]
        == "QUARANTINED"
    )
    rows[3] = (*rows[3][:3], 0)
    assert ingest(e, rows, "optional")["status"] == "QUARANTINED"


async def train_fixture(e):
    data = ingest(e, sample(3, True), "development", purposes=["train", "evaluate"])
    assert data["train"]
    j = lab_jobs.launch(
        e,
        "demo",
        lab_jobs.Start(
            action="start",
            dataset=data["id"],
            version=1,
            digest=data["digest"],
            method="linear",
            epochs=2,
            seed=5,
            confirmed=True,
            request_id="a" * 32,
        ),
    )
    await e.schedule(j)
    assert lab_jobs.get(e, j)["status"] == "COMPLETED"
    holdout = ingest(e, sample(30), "control")
    return j, holdout


@host
@run
async def test_offline_training_and_withdrawal(e):
    e.register(e.cwd, "demo")
    j, holdout = await train_fixture(e)
    ingest(e, sample(30), "other", contract=CONTRACT | {"revision": "d" * 40})
    with pytest.raises(ValueError):
        lab_release.evaluate(e, "demo", j, "other", 1)
    overlap = list(sample(30))
    overlap[0][2][4] = next(sample(3, True))[2][4]
    assert ingest(e, overlap, "overlap")["status"] == "READY"
    with pytest.raises(ValueError, match="holdout overlap"):
        lab_release.evaluate(e, "demo", j, "overlap", 1)
    with patch.object(lab_release, "active", side_effect=AssertionError):
        result = lab_release.evaluate(e, "demo", j, "control", 1)
        assert result == lab_release.evaluate(e, "demo", j, "control", 1)
    assert result["status"] == "PASSED" and result["metric"] == "context_bytes"
    ns = reg.scope(e, "demo")
    model = reg.fetch(e, ns, "model", j, 1)
    assert model["status"] == "CANDIDATE"
    assert lab_api.view(e, "demo")["models"][0]["block_reason"] == "offline_extract"
    with pytest.raises(ValueError):
        lab_release.eligible(e, "demo", model)
    assert lab_api.view(e, "demo")["comparisons"][0]["candidate"] == result["candidate"]
    reg.revoke(e, "demo", "control", 1, holdout["digest"])
    with pytest.raises(ValueError):
        lab_release.evaluate(e, "demo", j, "control", 1)
    public = lab_api.view(e, "demo")["comparisons"][0]
    assert public["status"] == "BLOCKED" and public["candidate"] == {}

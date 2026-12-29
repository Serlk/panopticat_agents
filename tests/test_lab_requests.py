"""Verify one-group inference, scheduler admission, signed bindings and timings."""

import json
from unittest.mock import patch

import pytest

from worker import lab_measurements, lab_requests, lab_workloads
from worker import lab_registry as reg
from worker import lab_release as release
from worker.store import Store

from .lab_inference_pilot import command
from .lab_request_pilot import classification, group, setup
from .test_lab_measurements import card, versions
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def test_preparation():
    q = group()
    candidate = q["candidates"][0]
    for change in (
        {"semantic": False},
        {"candidates": []},
        {"candidates": [candidate] * 33},
        {"candidates": [candidate | {"cosine": 1.1}]},
        {"candidates": [candidate | {"lexical": None, "cosine": None}]},
        {"candidates": [candidate | {"extra": [True]}]},
        {"question": 1},
        {"forbidden": "x"},
    ):
        with pytest.raises(ValueError):
            lab_requests.Request("rerank", reg.encode(q | change))
    with pytest.raises(ValueError):
        lab_requests.Request("linear", b'{"kind":"task","kind":"research"}')
    assert lab_requests.Request("linear", reg.encode(classification())).rows == [
        [1, 0, 0, 0, 1, -1]
    ]
    assert lab_requests.Request("rerank", reg.encode(q)).rows[1] == [
        1,
        1,
        1,
        1,
        1,
        0.6,
        0,
        5,
        1,
    ]


def test_stable_ties_and_zero_hit():
    q = group()
    q["candidates"][0].update(lexical=0, cosine=None)
    req = lab_requests.Request("rerank", reg.encode(q))
    result = json.loads(req.encode([{"score": 0.5, "model": "x", "digest": "y"}] * 2))
    assert result["order"] == result["baseline"] == [1, 0]


@host
@run
async def test_rank_cli(e):
    home = e.root.parent
    _, model = await setup(e, home, "rerank")
    raw = reg.encode(group(32))
    result = command(home, "request", raw, "rerank")
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["baseline"] == list(range(0, 32, 2)) + list(range(1, 32, 2))
    assert data["order"] == data["baseline"][16:] + data["baseline"][:16]
    assert data["model"] == model["id"] and data["advisory"]
    assert not versions(e)
    for value in (
        group() | {"private": "not-for-logs"},
        group() | {"benchmark": group()["benchmark"] | {"revision": "0" * 40}},
    ):
        result = command(home, "record-request", reg.encode(value), "rerank")
        assert (
            result.returncode == 2
            and not result.stdout
            and b"not-for-logs" not in result.stderr
        )
    assert not versions(e)
    result = command(home, "record-request", raw, "rerank")
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["protocol"] == "cpu-request-v1"
    assert report["rows"] == 32 and report["repetitions"] == 20
    assert report["mean_ms"] == pytest.approx(sum(report["stages_ms"].values()))
    assert (
        not {"order", "baseline", "scores", "candidates", "extra", "benchmark"}
        & report.keys()
    )
    sample = card(e)["inference"]
    assert sample["measurement_digest"] == report["measurement_digest"]
    assert sample["stages_ms"] == report["stages_ms"] and "scope" not in sample
    assert len(versions(e)) == 1
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    _, _, digest = versions(e)[0]
    artifact = reg.read(e.root, reg.scope(e, "demo"), digest)
    with pytest.raises(ValueError):
        lab_measurements.REPORT.validate_python(
            json.loads(artifact) | {"mean_ms": 1234}
        )


@host
@run
async def test_request_after_revoke_during_sort(e):
    directory, model = await setup(e, e.root.parent, "rerank")
    reader = Store(e.cfg, read_only=True)
    original = lab_requests.Request.encode

    def revoke(req, scores):
        out = original(req, scores)
        check = model["evaluation"]
        reg.revoke(e, "demo", check["dataset"], check["version"], check["digest"])
        return out

    try:
        with (
            patch.object(release, "PUBLIC", directory),
            patch.object(lab_requests.Request, "encode", revoke),
            pytest.raises(ValueError),
        ):
            lab_requests.run(
                reader, "demo", "rerank", reg.encode(group()), record=False
            )
        assert not versions(e)
        assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
        assert "inference" not in card(e)
    finally:
        reader.db.close()


@host
@run
async def test_linear_and_slot(e):
    home = e.root.parent
    directory, _ = await setup(e, home, "linear")
    raw = reg.encode(classification())
    token = lab_workloads.reserve(e, "RENDERING")
    try:
        result = command(home, "record-request", raw, "linear")
        assert result.returncode == 2 and not result.stdout and not versions(e)
    finally:
        lab_workloads.unreserve(e, token)
    result = command(home, "request", raw, "linear")
    assert result.returncode == 0
    answer = json.loads(result.stdout)
    assert (
        answer["positive"] and not answer["baseline"] and answer["target"] == "research"
    )
    with patch.object(release, "PUBLIC", directory):
        assert (
            answer["score"]
            == release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["score"]
        )
    assert command(home, "record-request", raw, "linear").returncode == 0
    assert card(e)["inference"]["rows"] == 1


@host
@run
async def test_separate_groups_and_atomic_failure(e):
    home = e.root.parent
    directory, _ = await setup(e, home, "rerank")
    qs = [group(2), group(4) | {"question": False}, group(1)]
    with patch.object(release, "PUBLIC", directory):
        expected = [
            json.loads(lab_requests.handle(e, "demo", "rerank", reg.encode(q))[0])
            for q in qs
        ]
        with patch.object(release, "verify", wraps=release.verify) as check:
            actual = json.loads(
                lab_requests.handle(e, "demo", "rerank", reg.encode(qs))[0]
            )
            assert actual == expected and check.call_count == 1
    assert [len(row["order"]) for row in actual] == [2, 4, 1]
    result = command(home, "record-request", reg.encode(qs), "rerank")
    assert result.returncode == 0
    report = card(e)["inference"]
    assert report["groups"] == 3 and report["rows"] == 7
    for extra in [
        group(32),
        group() | {"benchmark": group()["benchmark"] | {"target": "testing"}},
        {"unexpected": "bad"},
    ]:
        bad = command(home, "record-request", reg.encode(qs + [extra]), "rerank")
        assert bad.returncode == 2 and not bad.stdout
    assert (
        len(versions(e)) == 1
        and not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    )


@host
@run
async def test_revoke_while_releasing_slot(e):
    directory, model = await setup(e, e.root.parent, "linear")
    original = lab_workloads.release

    def release_after_revoke(writer, token):
        check = model["evaluation"]
        reg.revoke(e, "demo", check["dataset"], check["version"], check["digest"])
        original(writer, token)

    reader = Store(e.cfg, read_only=True)
    try:
        with (
            patch.object(release, "PUBLIC", directory),
            patch.object(lab_workloads, "release", release_after_revoke),
            pytest.raises(ValueError),
        ):
            lab_requests.run(
                reader, "demo", "linear", reg.encode(classification()), record=False
            )
        assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
        assert not versions(e)
    finally:
        reader.db.close()


def test_request_budget_and_exact_replay():
    with (
        patch.object(
            lab_requests,
            "handle",
            side_effect=[(b"first", [1] * 5), (b"changed", [1] * 5)],
        ),
        pytest.raises(ValueError, match="non-repeatable"),
    ):
        lab_requests.measure(None, "demo", "rerank", b"[]", None)
    with (
        patch.object(
            lab_requests, "handle", return_value=(b"first", [1] * 5)
        ) as handle,
        patch.object(lab_requests.time, "monotonic", side_effect=[0, 5]),
        pytest.raises(ValueError, match="budget exhausted"),
    ):
        lab_requests.measure(None, "demo", "rerank", b"[]", None)
    assert handle.call_count == 1

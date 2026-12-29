"""No provider calls. Both arms use disposable, arithmetic-only training fixtures."""

import json
import shutil
import subprocess
import sys
from unittest.mock import patch

import httpx
import pytest
from worker import lab_api, lab_backup, lab_jobs, usage
from worker import lab_paired as pair
from worker import lab_registry as reg
from worker.center import ORIGIN, app_for
from worker.policy import ROOT
from worker.store import Store

from .lab_inference_pilot import signed_fixture
from .test_lab_diagnostics import fixture, rows, upload
from .test_lab_pilots import holdout, train_reranker
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def another(e, first, dataset="independent1"):
    ns = reg.scope(e, "demo")
    a = reg.fetch(e, ns, "model", first, 1)
    j = lab_jobs.launch(
        e,
        "demo",
        lab_jobs.Start(
            action="start",
            dataset=a["dataset"],
            version=1,
            digest=a["source"],
            method=a["architecture"],
            epochs=8,
            seed=5,
            confirmed=True,
            request_id="e" * 32,
        ),
    )
    await e.schedule(j)
    assert reg.fetch(e, ns, "model", j, 1)["status"] == "CANDIDATE"
    return pair.Request(baseline=first, candidate=j, dataset=dataset, version=1)


QUALITY_OPTIONS = (
    "--hypothesis",
    "quality",
    "--min-gain",
    "0.01",
    "--max-p95-ms",
    "100",
)


def cli(home, req, *options):
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "worker.lab_paired",
            "demo",
            req.baseline,
            req.candidate,
            req.dataset,
            str(req.version),
            *options,
        ],
        cwd=ROOT,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "TEST_ISOLATION": "1"},
        capture_output=True,
        timeout=20,
        check=False,
    )


def cards(e):
    return lab_api.view(e, "demo")["paired"]


def test_order_and_paired_statistics():
    order = []

    def prob(w, x):
        order.append(w)
        return w

    ticks = iter(n for _ in range(10) for n in (0, 10, 20, 50, 60, 80, 90, 120))
    with (
        patch.object(pair.lab_cpu, "prob", side_effect=prob),
        patch.object(pair.time, "perf_counter_ns", side_effect=ticks),
    ):
        stats, delta = pair.timed([0], [1, 2])
    assert order == [1, 2] + [1, 2, 2, 1] * 10
    assert delta == {
        "ab_delta_ms": 20 / 1e6,
        "ba_delta_ms": -10 / 1e6,
        "median_delta_ms": 5 / 1e6,
    }
    assert stats[0]["p50_ms"] == 20 / 1e6 and stats[1]["p95_ms"] == 30 / 1e6
    with (
        patch.object(pair.lab_cpu, "prob", side_effect=[1, 2, 3]),
        pytest.raises(ValueError),
    ):
        pair.timed([0], [1, 2])
    with (
        patch.object(pair.time, "monotonic", side_effect=[0, 11]),
        pytest.raises(ValueError),
    ):
        pair.timed([[]], [[0], [0]])


@host
@run
async def test_cli_and_unchanged_usage(e):
    home = e.root.parent
    _, a = await signed_fixture(e, home)
    req = await another(e, a["id"])
    ns = reg.scope(e, "demo")
    before = reg.entries(e, ns, "model")
    counts = usage.codex_usage(e)
    with e.lock("capacity", shared=True), pytest.raises(ValueError, match="busy"):
        pair.record(e, "demo", req)
    from worker import lab_workloads

    reservation = lab_workloads.reserve(e, "RENDERING")
    try:
        with pytest.raises(ValueError, match="reserved"):
            pair.record(e, "demo", req)
    finally:
        lab_workloads.unreserve(e, reservation)
    with (
        patch.object(pair, "algorithm", side_effect=["1" * 64, "2" * 64]),
        pytest.raises(ValueError, match="algorithm changed"),
    ):
        pair.record(e, "demo", req)
    assert not cards(e)
    result = cli(home, req)
    assert result.returncode == 0, result.stderr
    sample = json.loads(result.stdout)
    assert sample["rows"] == sample["groups"] == 60 and sample["pairs"] == 20
    assert sample["a"]["score"] == sample["b"]["score"] == 1 and sample["rule"] == 0
    assert sample["a"]["weights"] == a["digest"] != sample["b"]["weights"]
    assert sample["request"] == req.model_dump()
    scores = sample["secondary_scores"]
    assert scores["accuracy"] == {"a": 1, "b": 1}
    assert scores["fn"] == scores["fp"] == {"a": 0, "b": 0}
    assert scores["ece"]["a"] != scores["ece"]["b"]
    assert "loss" in scores and "brier" in scores
    assert "scope" not in sample and "incident100" not in str(sample)
    assert counts == usage.codex_usage(e) and counts["measured"] == 0
    assert reg.entries(e, ns, "model") == before
    with patch.object(pair.lab_cpu, "prob", side_effect=AssertionError):
        assert cards(e) == [sample]
    assert pair.public(e, "demo", "0" * 64) == []
    event = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE event_type='LAB_PAIRED_BENCHMARK'"
    ).fetchone()
    assert json.loads(event[0]) == {"status": "RECORDED", "version": 1}
    again = cli(home, req)
    with patch.object(pair, "capture", wraps=pair.capture) as check:
        assert again.returncode == 0 and cards(e) == [json.loads(again.stdout), sample]
        assert check.call_count == 1
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    assert cli(home, req.model_copy(update={"baseline": req.candidate})).returncode == 2
    reg.path_for(e.root, ns, sample["digest"]).write_bytes(b"bad")
    assert cards(e) == [json.loads(again.stdout)]


@host
@run
async def test_offline_rerank_and_restore(e):
    first = await train_reranker(e, serve=False)
    holdout(e, 30)
    req = await another(e, first, "reference")
    holdout(e, 29, "small")
    with pytest.raises(ValueError, match="insufficient support"):
        pair.record(e, "demo", req.model_copy(update={"dataset": "small"}))
    result = pair.record(e, "demo", req)
    assert result["metric"] == "ndcg_at_5" and result["groups"] == 30
    assert result["secondary_scores"] == {
        "mrr": {"a": 1, "b": 1},
        "recall_at_5": {"a": 1, "b": 1},
        "precision_at_5": {"a": 0.2, "b": 0.2},
    }
    ns = reg.scope(e, "demo")
    raw = json.loads(reg.read(e.root, ns, result["digest"]))
    legacy = {k: v for k, v in raw.items() if k != "secondary_scores"}
    assert reg.encode(pair.fields(pair.Report.model_validate(legacy))) == reg.encode(
        legacy
    )
    for bad in ({"unverified": {"a": 1, "b": 1}}, {"mrr": {"a": 0, "b": 1.1}}):
        with pytest.raises(ValueError):
            pair.Report.model_validate(
                raw | {"secondary_scores": raw["secondary_scores"] | bad}
            )
    assert cards(e) == [result]
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_backup.restrict_restored(e, dst)
        lab_backup.verify(dst)
        assert not pair.public(dst, "demo", reg.scope(dst, "demo"))
        assert (
            reg.fetch(dst, reg.scope(dst, "demo"), pair.KIND, result["id"], 1)["status"]
            == "HISTORICAL"
        )
    finally:
        dst.db.close()


@host
@run
async def test_different_contract_and_revocation(e):
    e.register(e.cwd, "demo")
    a, _ = await fixture(e, serve=False)
    b, _ = await fixture(e, key="2", epochs=8, serve=False)
    req = pair.Request(baseline=a, candidate=b, dataset="independent1", version=1)
    upload(e, "diag_storage", "other", rows("diag_storage", 100, 60))
    for dataset in ("other", "training1"):
        with pytest.raises(ValueError):
            pair.record(e, "demo", req.model_copy(update={"dataset": dataset}))
    assert not cards(e)
    pair.record(e, "demo", req)
    assert len(cards(e)) == 1
    original = pair.timed

    def revoked(*args):
        values = original(*args)
        ns = reg.scope(e, "demo")
        reg.revoke(
            e,
            "demo",
            "training1",
            1,
            reg.fetch(e, ns, "dataset", "training1", 1)["digest"],
        )
        return values

    with patch.object(pair, "timed", side_effect=revoked), pytest.raises(ValueError):
        pair.record(e, "demo", req)
    assert not cards(e)
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    assert (
        e.db.execute(
            "SELECT count(*) FROM events WHERE event_type='LAB_PAIRED_BENCHMARK'"
        ).fetchone()[0]
        == 1
    )


@host
@run
async def test_read_only_for_owner_and_scope(e):
    _, a = await signed_fixture(e, e.root.parent)
    req = await another(e, a["id"])
    report = pair.record(e, "demo", req)
    url = "/api/lab/demo"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)), base_url=ORIGIN
    ) as client:
        assert (await client.get(url)).status_code == 401
        client.headers["origin"] = ORIGIN
        for role in ("read", "control"):
            client.cookies.clear()
            code = (await client.post("/api/session", json={})).json()["code"]
            e.pair({"code": code, "role": role})
            view = await client.get(url)
            if role == "read":
                assert view.status_code == 403
                assert (
                    "LAB_PAIRED_BENCHMARK"
                    not in (await client.get("/api/monitor")).text
                )
            else:
                assert view.json()["paired"] == [report]
                client.headers["x-csrf"] = (
                    await client.post("/api/session", json={})
                ).json()["csrf"]
                assert (
                    await client.post(
                        url, json={"action": "paired_benchmark", "report": report}
                    )
                ).status_code >= 400
    other = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(other)}
    )
    e.register(other, "sibling")
    ns, dst = reg.scope(e, "demo"), reg.scope(e, "sibling")
    reg.put(e.root, dst, reg.read(e.root, ns, report["digest"]))
    e.db.execute(
        "INSERT INTO lab_objects SELECT ?,kind,id,version,digest,body FROM lab_objects WHERE scope=? AND kind=?",
        (dst, ns, pair.KIND),
    )
    with patch.object(pair, "capture", side_effect=AssertionError):
        assert lab_api.view(e, "sibling")["paired"] == []
    assert cards(e) == [report]
    reg.revoke(e, "demo", req.dataset, req.version, report["test_digest"])
    assert not cards(e)
    with pytest.raises(ValueError):
        pair.record(e, "demo", req)


@host
@run
async def test_rerank_confirmation_cannot_reuse_same_holdout(e):
    from worker import lab_release

    first = await train_reranker(e)
    holdout(e, 30)
    req = await another(e, first, "reference")
    report = lab_release.evaluate(e, "demo", first, "reference", 1)
    assert report["status"] == "PASSED"
    assert lab_release.evaluate(e, "demo", first, "reference", 1) == report
    with pytest.raises(ValueError, match="holdout already exposed"):
        lab_release.evaluate(e, "demo", req.candidate, "reference", 1)


@host
@run
async def test_exploratory_rank_report_excludes_renamed_rows_from_confirmation(e):
    from worker import lab_release

    from .test_lab_pilots import FUSION, rank_rows
    from .test_lab_registry import manifest

    first = await train_reranker(e)
    holdout(e, 30)
    req = await another(e, first, "reference")
    pair.record(e, "demo", req)

    def upload_rank(name, shift):
        entries = []
        for s, g, x, y in rank_rows(30, reverse=True):
            x[7] += shift
            entries.append(reg.encode({"split": s, "group": name + g, "x": x, "y": y}))
        raw = b"\n".join(entries)
        reg.ingest(
            e,
            manifest(
                raw, id=name, method="rerank", benchmark=FUSION, purposes=["evaluate"]
            ),
            raw,
        )

    upload_rank("copy", 0)
    with pytest.raises(ValueError, match="holdout already exposed"):
        lab_release.evaluate(e, "demo", first, "copy", 1)
    # A rollback can create an old comparison after earlier confirmations.
    # Simulate persisted legacy records with no reservations.
    e.db.execute(
        "INSERT INTO lab_holdouts VALUES(?,?,?)",
        (reg.scope(e, "demo"), "rank1:legacy-checked", "obsolete"),
    )
    e.db.execute(
        "DELETE FROM lab_holdouts WHERE tag GLOB 'rank1:*' AND tag!='rank1:legacy-checked'"
    )
    with pytest.raises(ValueError, match="holdout already exposed"):
        lab_release.evaluate(e, "demo", first, "copy", 1)
    upload_rank("newset", 40)
    assert lab_release.evaluate(e, "demo", first, "newset", 1)["status"] == "PASSED"


@host
@run
async def test_rank_crash_spends_holdout_before_scorer(e):
    from worker import lab_release

    first = await train_reranker(e)
    holdout(e, 30)
    with (
        patch.object(
            lab_release.time, "process_time_ns", side_effect=RuntimeError("aborted")
        ),
        pytest.raises(RuntimeError, match="aborted"),
    ):
        lab_release.evaluate(e, "demo", first, "reference", 1)
    with pytest.raises(ValueError, match="holdout already exposed"):
        lab_release.evaluate(e, "demo", first, "reference", 1)


@host
@run
async def test_rank_proof_rechecked_at_shadow_and_after_earlier_backup(e):
    from worker import lab_release

    key = await train_reranker(e)
    holdout(e, 30)
    ns = reg.scope(e, "demo")
    other = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "earlier")})
    )
    try:
        e.db.backup(other.db)
        lab_backup.verify(e, other.root)
        proof = lab_release.evaluate(e, "demo", key, "reference", 1)
        lab_backup.restrict_restored(e, other)
        with pytest.raises(ValueError, match="holdout already exposed"):
            lab_release.evaluate(other, "demo", key, "reference", 1)
        e.db.execute(
            "DELETE FROM lab_holdouts WHERE scope=? AND trial=?", (ns, proof["id"])
        )
        with pytest.raises(ValueError, match="missing ranking reservations"):
            lab_release.transition(e, "demo", key, "shadow", proof["weights"])
    finally:
        other.db.close()

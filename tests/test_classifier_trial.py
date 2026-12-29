"""One-use trials in disposable registries. No provider, deployment or private data."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from worker import classifier_trial as trial
from worker import lab_api, lab_backup, lab_paired, lab_pilots
from worker import lab_registry as reg
from worker import lab_release as release
from worker.policy import ROOT
from worker.store import Store

from .test_lab_paired import another
from .test_lab_release import CATEGORY, classifier_fixture, independent, manifest
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def register(e, job, name="external"):
    return release.evaluate(e, "demo", job, name, 1, declare=True)


def score(e, job, receipt):
    return release.evaluate(e, "demo", job, "external", 1, plan=receipt)


def cards(e):
    return lab_api.view(e, "demo")["classifier_trials"]


@host
@run
async def test_prospective(e):
    job, *_ = await classifier_fixture(e)
    with pytest.raises(ValueError, match="register classifier"):
        score(e, job, None)
    other = Store(e.cfg, existing=True)
    try:
        compare = lab_pilots.compare

        def step(*args):
            assert not e.db.in_transaction
            assert trial.public(other, reg.scope(e, "demo"))[0]["status"] == "STARTED"
            with pytest.raises(ValueError, match="busy"):
                score(other, job, receipt)
            return compare(*args)

        with (
            patch.object(lab_pilots, "stamp", return_value=lab_pilots.stamp()),
            patch.object(lab_pilots, "compare", side_effect=step) as spy,
        ):
            plan = register(e, job)
            assert plan == register(other, job)
            assert plan["status"] == "READY" and plan["groups"] == 92
            assert cards(e)[0]["status"] == "READY"
            receipt = plan["digest"]
            with pytest.raises(ValueError, match="wrong classifier"):
                score(e, job, "a" * 64)
            with (
                patch.object(trial, "criteria", return_value={}),
                pytest.raises(ValueError, match="plan changed"),
            ):
                score(e, job, receipt)
            spy.assert_not_called()
            report = score(e, job, receipt)
            assert report == score(other, job, receipt)
            assert report["trial"]["digest"] == receipt and report["cpu_ms"] >= 0
            assert report["trial"]["registered_at"] <= report["created"]
            spy.assert_called_once()
            assert cards(e)[0]["verdict"] == "PASSED"
            assert "claims" not in str(cards(e))
            ns = reg.scope(e, "demo")
            assert [
                r[0]
                for r in e.db.execute(
                    "SELECT status FROM lab_history WHERE kind=? ORDER BY at",
                    (trial.KIND,),
                )
            ] == ["READY", "STARTED", "RECORDED"]
            e.db.execute(
                "UPDATE lab_objects SET body=json_set(body,'$.result.digest','oops') WHERE kind=?",
                (trial.KIND,),
            )
            with pytest.raises(ValueError):
                score(e, job, receipt)
            assert cards(e)[0]["status"] == "BLOCKED"
            assert (
                lab_api.view(e, "demo")["comparisons"][0]["reason"] == "invalid_report"
            )
            assert reg.fetch(e, ns, "model", job, 1)["status"] == "VALIDATED"
    finally:
        other.db.close()


@host
@run
async def test_overlap(e):
    job, raw, *_ = await classifier_fixture(e)
    register(e, job)
    for name, group, number in [
        ("samegroup", "external_5", 52),
        ("samevector", "g", 5.0000001),
    ]:
        buf = reg.encode(
            {
                "split": "test",
                "group": group,
                "x": [1, 0, 0, 0, number, -number],
                "y": 1,
            }
        )
        reg.ingest(
            e, manifest(buf, benchmark=CATEGORY, id=name, purposes=["evaluate"]), buf
        )
        with pytest.raises(ValueError, match="already exposed"):
            register(e, job, name)
    buf = (
        raw
        + b"\n"
        + b"\n".join(
            reg.encode(
                {"split": s, "group": s, "x": [1, 0, 0, 0, i, -i], "y": int(i > 0)}
            )
            for i, s in [(1, "train"), (-1, "train"), (2, "validation")]
        )
    )
    with pytest.raises(ValueError, match="already exposed"):
        reg.ingest(e, manifest(buf, benchmark=CATEGORY, id="training"), buf)
    with pytest.raises(ValueError, match="already exposed"):
        reg.ingest(e, manifest(buf, id="untyped"), buf)
    request = await another(e, job, "external")
    with pytest.raises(ValueError, match="already exposed"):
        lab_paired.record(e, "demo", request)
    independent(e, "unused", 2)
    lab_paired.record(e, "demo", request.model_copy(update={"dataset": "unused"}))
    with pytest.raises(ValueError, match="already exposed"):
        register(e, job, "unused")


@host
@run
async def test_abort(e):
    job, _raw, _, test = await classifier_fixture(e)
    plan = register(e, job)
    ns = reg.scope(e, "demo")
    compare = lab_pilots.compare

    def changed(*args):
        outcome = compare(*args)
        e.db.execute(
            "DELETE FROM lab_holdouts WHERE trial=? AND tag=(SELECT min(tag) FROM lab_holdouts WHERE trial=?)",
            (plan["id"], plan["id"]),
        )
        return outcome

    with (
        patch.object(lab_pilots, "stamp", return_value=lab_pilots.stamp()),
        patch.object(lab_pilots, "compare", side_effect=changed),
        pytest.raises(ValueError, match="missing reservations"),
    ):
        score(e, job, plan["digest"])
    assert cards(e)[0]["status"] == "INTERRUPTED"
    assert not reg.entries(e, ns, "comparison")
    assert reg.fetch(e, ns, "model", job, 1)["status"] == "CANDIDATE"
    reg.revoke(e, "demo", "external", 1, test["digest"])
    assert cards(e) == [{"id": plan["id"], "status": "BLOCKED"}]


@host
@run
async def test_orphan_and_restore(e):
    job, *_ = await classifier_fixture(e)
    plan = register(e, job)
    ns = reg.scope(e, "demo")
    with e.transaction():
        trial.transition(e, "demo", ns, trial.load(e, ns, plan["id"])[1], "STARTED")
    for _ in range(2):
        with pytest.raises(ValueError, match="consumed"):
            score(e, job, plan["digest"])
    assert cards(e)[0]["status"] == "INTERRUPTED"
    independent(e, "nexttest", 2)
    register(e, job, "nexttest")
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        independent(e, "postbackup", 3)
        register(e, job, "postbackup")
        lab_backup.restrict_restored(e, dst)
        lab_backup.verify(dst)
        assert [x["status"] for x in trial.public(dst, ns)] == ["HISTORICAL"] * 2
        with pytest.raises(ValueError):
            register(dst, job, "nexttest")
        independent(dst, "postbackup", 3)
        with pytest.raises(ValueError, match="already exposed"):
            register(dst, job, "postbackup")
        independent(dst, "renamed", 3)
        with pytest.raises(ValueError, match="already exposed"):
            register(dst, job, "renamed")
    finally:
        dst.db.close()


@host
@run
async def test_owner_cli(e):
    job, *_ = await classifier_fixture(e)
    home = e.root.parent / "owner"
    directory = home / ".config/kimi-worker"
    directory.mkdir(mode=0o700, parents=True)
    config = (
        (ROOT / "config.example.toml")
        .read_text()
        .replace('"~/.local/state/kimi-worker"', json.dumps(str(e.root)))
        .replace('"~/.local/share/kimi-worker-demo"', json.dumps(str(e.cwd)))
    )
    (directory / "config.toml").write_text(config)

    def cli(action, *args):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "worker.lab_release",
                "demo",
                action,
                job,
                "--dataset",
                "external",
                "--version",
                "1",
                *args,
            ],
            check=False,
            capture_output=True,
            timeout=20,
            cwd=ROOT,
            env={"HOME": str(home), "PATH": "/usr/bin:/bin", "TEST_ISOLATION": "1"},
        )

    receipt = json.loads(cli("plan-classifier").stdout)
    assert cli("evaluate").returncode
    result = json.loads(cli("evaluate", "--plan", receipt["digest"]).stdout)
    assert result["status"] == "PASSED"
    assert result["trial"]["digest"] == receipt["digest"]


@host
@run
async def test_restore_before_legacy_measurement(e):
    job, *_ = await classifier_fixture(e)
    request = await another(e, job, "external")
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "pretrial")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_paired.record(e, "demo", request)
        # Simulate the prior release which archived scores but did not tag exposures.
        e.db.execute("DELETE FROM lab_holdouts WHERE tag GLOB 'cat1:*'")
        lab_backup.restrict_restored(e, dst)
        assert not dst.db.execute(
            "SELECT count(*) FROM lab_objects WHERE kind='paired_benchmark'"
        ).fetchone()[0]
        with pytest.raises(ValueError, match="already exposed"):
            register(dst, job)
        independent(dst, "renamed", 0)
        with pytest.raises(ValueError, match="already exposed"):
            register(dst, job, "renamed")
        independent(dst, "independent", 2)
        assert register(dst, job, "independent")["status"] == "READY"
    finally:
        dst.db.close()


@host
@run
async def test_lost_grant_during_score(e):
    job, _, _, test = await classifier_fixture(e)
    plan = register(e, job)
    compare = lab_pilots.compare

    def revoked(*args):
        outcome = compare(*args)
        reg.revoke(e, "demo", "external", 1, test["digest"])
        return outcome

    with (
        patch.object(lab_pilots, "stamp", return_value=lab_pilots.stamp()),
        patch.object(lab_pilots, "compare", side_effect=revoked),
        pytest.raises(ValueError),
    ):
        score(e, job, plan["digest"])
    assert not reg.entries(e, reg.scope(e, "demo"), "comparison")
    assert cards(e) == [{"id": plan["id"], "status": "BLOCKED"}]


@host
@run
async def test_publication_expiry_and_maintenance(e):
    job, _, _, test = await classifier_fixture(e)
    with e.lock("lab-measurement"), pytest.raises(ValueError, match="busy"):
        register(e, job)
    assert not cards(e)
    plan = register(e, job)
    persist = release.persist
    with patch.object(trial, "time", wraps=trial.time) as clock:

        def expired(*args):
            persist(*args)
            clock.time.return_value = test["expires"]

        with (
            patch.object(release, "persist", side_effect=expired),
            pytest.raises(ValueError, match="expired grant"),
        ):
            score(e, job, plan["digest"])
    assert cards(e)[0]["status"] == "INTERRUPTED"
    assert not reg.entries(e, reg.scope(e, "demo"), "comparison")
    assert reg.fetch(e, reg.scope(e, "demo"), "model", job, 1)["status"] == "CANDIDATE"


@host
@run
async def test_legacy_interrupted_pair(e):
    from worker import lab_hypothesis

    job, *_ = await classifier_fixture(e)
    request = await another(e, job, "external")
    criteria = lab_hypothesis.Criteria(
        hypothesis="quality", min_gain=0.01, min_saved_ms=0, max_p95_ms=100
    )
    with (
        patch.object(lab_paired, "run_once", side_effect=ValueError("broken")),
        pytest.raises(ValueError, match="broken"),
    ):
        lab_paired.record(e, "demo", request, criteria)
    assert (
        reg.entries(e, reg.scope(e, "demo"), "paired_plan")[0]["status"]
        == "INTERRUPTED"
    )
    e.db.execute("DELETE FROM lab_holdouts WHERE tag GLOB 'cat1:*'")
    with pytest.raises(ValueError, match="already exposed"):
        register(e, job)


@host
@run
async def test_offline_cached_trial_and_alias(e):
    job, raw, *_ = await classifier_fixture(e, serve=False)
    plan = register(e, job)
    report = score(e, job, plan["digest"])
    assert report["status"] == "PASSED"
    assert reg.fetch(e, reg.scope(e, "demo"), "model", job, 1)["status"] == "CANDIDATE"
    with (
        patch.object(lab_pilots, "stamp", return_value=lab_pilots.stamp()),
        patch.object(lab_pilots, "compare", side_effect=AssertionError),
    ):
        assert score(e, job, plan["digest"]) == report
    reg.ingest(
        e, manifest(raw, benchmark=CATEGORY, id="alias", purposes=["evaluate"]), raw
    )
    with pytest.raises(ValueError, match="plan changed"):
        register(e, job, "alias")


@host
@run
async def test_old_approval_and_new_release(e):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    job, *_ = await classifier_fixture(e)
    ns = reg.scope(e, "demo")
    # Simulate the former protocol. It scored the same rule without registration.
    with patch.object(trial, "applies", return_value=False):
        report = score(e, job, None)
    assert "trial" not in report

    def model():
        return reg.fetch(e, ns, "model", job, 1)

    def change(action, **args):
        return release.transition(e, "demo", job, action, model()["digest"], **args)

    assert (
        lab_api.view(e, "demo")["models"][0]["block_reason"] == "reassessment_required"
    )
    with pytest.raises(ValueError, match="reassessment"):
        change("shadow")
    key = Ed25519PrivateKey.generate()
    with patch.object(
        release, "reviewer", return_value=key.public_key().public_bytes_raw()
    ):
        with patch.object(trial, "CATEGORIES", frozenset()):
            change("shadow")
            change("approve", signature=key.sign(release.challenge(ns, model())))
            change("activate", confirmed=True)
        assert release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["model"] == job


@host
@run
async def test_revoked_report_reason(e):
    job, _, _, test = await classifier_fixture(e)
    score(e, job, register(e, job)["digest"])
    reg.revoke(e, "demo", "external", 1, test["digest"])
    card = lab_api.view(e, "demo")["comparisons"][0]
    assert card["reason"] == "permission_withdrawn" and not card["candidate"]

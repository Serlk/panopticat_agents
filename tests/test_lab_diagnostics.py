"""Arithmetic-only incident fixtures in disposable registries. No live logs."""

import json
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from worker import lab_api, lab_jobs
from worker import lab_diagnostics as diag
from worker import lab_registry as reg
from worker import lab_release as release

from .test_lab_registry import manifest
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def contract(target="diag_memory"):
    return reg.Benchmark(
        target=target,
        revision="c" * 40,
        features_sha256=diag.FEATURES,
        configuration_sha256=diag.catalog_digest("b" * 64, ["1" * 64, "2" * 64])
        if target == "diag_known_issue"
        else "b" * 64,
    )


def observation(target, i):
    flags = dict.fromkeys(diag.FLAGS, 0)
    ratios = dict.fromkeys(diag.RATIOS, 0)
    ratios["elapsed_fraction"] = i / 1000
    ratios[
        {
            "diag_memory": "memory_pressure",
            "diag_storage": "storage_pressure",
            "diag_known_issue": "signature_overlap",
        }.get(target, "elapsed_fraction")
    ] = i % 2
    return {
        "benchmark": contract(target).model_dump(),
        "origin": "worker",
        "flags": flags,
        "ratios": ratios,
    }


def rows(target, start, n):
    for i in range(start, start + n):
        split = (
            "test"
            if start
            else ("train" if i < 32 else ("validation" if i < 36 else "test"))
        )
        yield (
            split,
            "incident" + str(i),
            diag.observe(contract(target), observation(target, i)),
            i % 2,
        )


def upload(e, target, key, samples, **kw):
    raw = b"\n".join(
        reg.encode({"split": s, "group": g, "x": x, "y": y}) for s, g, x, y in samples
    )
    opts = {
        "id": key,
        "benchmark": contract(target).model_dump(),
        "purposes": ["evaluate"],
    } | kw
    return reg.ingest(e, manifest(raw, **opts), raw)


def test_stamp_isolated_from_routing():
    current = diag.stamp()
    with patch.object(diag.lab_pilots, "stamp", side_effect=AssertionError):
        assert current == diag.stamp()
    with patch.object(diag.lab_pilots, "MIN_GROUPS", 40):
        assert current != diag.stamp()


def test_reference_rules():
    expected = {
        "diag_auth": "auth_signal",
        "diag_quota": "quota_signal",
        "diag_rate_limit": "rate_limit_signal",
        "diag_network": "network_signal",
        "diag_timeout": "deadline_exceeded",
        "diag_kill": "kill_signal",
        "diag_traceback": "traceback_header",
        "diag_structured": "structured_record",
        "diag_known_issue": "exact_signature",
        "diag_memory": "oom_event",
        "diag_storage": "enospc",
    }
    assert set(expected) == set(diag.TARGETS)
    for target, signal in expected.items():
        obs = observation(target, 1)
        obs["flags"][signal] = 1
        x = diag.observe(contract(target), obs)
        assert [k for k in diag.TARGETS if diag.rule(k, x)] == [target]
    # A kill, including exit 137, gives no positive memory label.
    with pytest.raises(ValueError):
        diag.observe(contract(), observation("diag_memory", 1) | {"log": "ignored?"})
    with pytest.raises(ValueError):
        diag.observe(contract(), observation("diag_storage", 1))


def test_false_alarms_and_minimum_class_support():
    target = "diag_memory"
    sample = list(rows(target, 100, 60))
    w = [0.0] * len(sample[0][2]) + [-2]
    w[-6] = 4

    def compare(data, weights=w, old=None):
        return diag.compare(data, contract(), weights, old)

    assert compare(sample[:-1])["status"] == "INCONCLUSIVE"
    assert compare(sample, w, w)["reason"] == "incumbent_not_beaten"
    assert compare(sample)["candidate"]["ece"] == pytest.approx(0.119202922)
    assert compare(sample)["baseline"]["fn"] == 30
    assert compare(sample)["candidate"]["tn"] == 30
    sample[0][2][-5] = 1
    result = compare(sample)
    assert result["candidate"]["f1"] > result["baseline"]["f1"]
    assert result["status"] == "NOT_IMPROVED" and result["candidate"]["fp"] == 1


def test_reject_ambiguous_measurements(e):
    e.register(e.cwd, "demo")
    a, b = list(rows("diag_memory", 100, 2))

    def bad(key, data, **kw):
        assert upload(e, "diag_memory", key, data, **kw)["status"] == "QUARANTINED"

    bad("repeat", [a, a])
    bad("group", [a, (b[0], a[1], b[2], b[3])])
    bad(
        "wrong-schema",
        [a, b],
        benchmark=contract().model_dump() | {"features_sha256": "d" * 64},
    )
    bad("wrong-method", [a, b], method="rerank")
    b[2][4] = 0.5
    bad("bad-flag", [a, b])


async def fixture(e, target="diag_memory", key="1", epochs=3, *, serve=True):
    train = upload(
        e,
        target,
        "training" + key,
        rows(target, 0, 40),
        purposes=["train", "evaluate"] + (["serve"] if serve else []),
    )
    assert train["train"]
    job = lab_jobs.launch(
        e,
        "demo",
        lab_jobs.Start(
            action="start",
            dataset=train["id"],
            version=1,
            digest=train["digest"],
            method="linear",
            epochs=epochs,
            seed=5,
            confirmed=True,
            request_id=key * 32,
        ),
    )
    await e.schedule(job)
    assert lab_jobs.get(e, job)["status"] == "COMPLETED"
    holdout = upload(e, target, "independent" + key, rows(target, 100, 60))
    report = release.evaluate(e, "demo", job, holdout["id"], 1)
    assert report["status"] == "PASSED"
    return job, report


@host
@run
async def test_two_diagnostics_and_rollback(e):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    key = Ed25519PrivateKey.generate()

    def model(j):
        return reg.fetch(e, ns, "model", j, 1)

    def change(j, action, **kw):
        return release.transition(e, "demo", j, action, model(j)["digest"], **kw)

    def predict(target):
        return release.predict(e, "demo", target, observation(target, 101))

    def approve(j):
        with pytest.raises(ValueError):
            change(j, "activate", confirmed=True)
        change(j, "shadow")
        change(j, "approve", signature=key.sign(release.challenge(ns, model(j))))
        change(j, "activate", confirmed=True)

    with patch.object(
        release, "reviewer", return_value=key.public_key().public_bytes_raw()
    ):
        first, r = await fixture(e)
        assert r == release.evaluate(e, "demo", first, "independent1", 1)
        copy = model(first)
        copy["evaluation"]["slot"] = "diag_storage"
        with pytest.raises(ValueError, match="invalid or stale"):
            release.check_report(e, ns, copy)
        approve(first)
        second, r = await fixture(e, "diag_storage", "2")
        assert r["active_id"] is None
        approve(second)
        assert predict("diag_memory")["model"] == first
        assert predict("diag_storage")["model"] == second
        assert release.active(e, ns, "linear") is None
        assert all(
            m.get("diagnostic") in diag.TARGETS
            for m in lab_api.view(e, "demo")["models"]
        )
        with pytest.raises(ValueError):
            release.predict(e, "demo", "diag_memory", observation("diag_storage", 101))
        with pytest.raises(ValueError):
            release.predict(
                e,
                "demo",
                "diag_memory",
                observation("diag_memory", 101)
                | {"benchmark": contract().model_dump() | {"revision": "d" * 40}},
            )
        third, r = await fixture(e, "diag_memory", "3", epochs=8)
        assert r["active_id"] == first
        approve(third)
        assert predict("diag_memory")["model"] == third
        # A foreign predecessor cannot be used even with the same shape.
        original = model(third)
        release.persist(e, "demo", ns, original | {"previous": second})
        with pytest.raises(ValueError, match="unknown predecessor"):
            change(third, "rollback", confirmed=True)
        release.persist(e, "demo", ns, original)
        change(third, "rollback", confirmed=True)
        assert predict("diag_memory")["model"] == first
        assert predict("diag_storage")["model"] == second
        reg.revoke(
            e,
            "demo",
            "independent1",
            1,
            reg.fetch(e, ns, "dataset", "independent1", 1)["digest"],
        )
        with pytest.raises(ValueError):
            predict("diag_memory")
        assert predict("diag_storage")["advisory"]
        events = e.db.execute(
            "SELECT sanitized_payload FROM events WHERE event_type='LAB_COMPARISON'"
        ).fetchall()
        assert len(events) == 3 and all(
            set(json.loads(ev[0])) == {"status", "version"} for ev in events
        )


@host
@run
async def test_issue_catalog(e):
    e.register(e.cwd, "demo")
    target = "diag_known_issue"
    job, _ = await fixture(e, target, key="6")
    ns = reg.scope(e, "demo")
    key = Ed25519PrivateKey.generate()

    def model():
        return reg.fetch(e, ns, "model", job, 1)

    def change(action, **kw):
        release.transition(e, "demo", job, action, model()["digest"], **kw)

    with patch.object(
        release, "reviewer", return_value=key.public_key().public_bytes_raw()
    ):
        change("shadow")
        change("approve", signature=key.sign(release.challenge(ns, model())))
        change("activate", confirmed=True)
        a, b = "1" * 64, "2" * 64
        value = observation(target, 101)
        del (
            value["flags"]["exact_signature"],
            value["flags"]["same_component"],
            value["ratios"]["signature_overlap"],
        )
        value.update(config="b" * 64, issues={a: [0, 0, 1], b: [0, 0, 0]})

        def query():
            return release.predict(e, "demo", target, value)

        assert query()["match"] == a
        value["issues"][b] = [0, 0, 1]
        assert query()["status"] == "AMBIGUOUS" and query()["match"] is None
        value["issues"][a] = value["issues"][b] = [0, 0, 0]
        assert query()["status"] == "UNMATCHED"
        value["issues"]["3" * 64] = value["issues"].pop(a)
        with pytest.raises(ValueError, match="wrong issue catalog"):
            query()

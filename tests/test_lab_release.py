"""Arithmetic contract checks on a disposable, offline toy estimator. No deployment."""

from unittest.mock import patch

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from worker import lab_api
from worker import lab_jobs as lab
from worker import lab_registry as reg
from worker import lab_release as release

from .test_lab_pilots import CATEGORY
from .test_lab_registry import manifest
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def classifier_fixture(e, name="fixture", request_id="b" * 32, *, serve=True):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    raw = b"\n".join(
        reg.encode({"split": s, "group": s, "x": [1, 0, 0, 0, i, -i], "y": int(i > 0)})
        for i, s in ((-1, "train"), (1, "train"), (2, "validation"), (-3, "test"))
    )
    data = reg.ingest(
        e,
        manifest(
            raw,
            id=name,
            benchmark=CATEGORY,
            purposes=["train", "evaluate", "serve"] if serve else ["train", "evaluate"],
        ),
        raw,
    )
    req = lab.Start(
        action="start",
        dataset=name,
        version=1,
        digest=data["digest"],
        method="linear",
        epochs=1,
        seed=5,
        confirmed=True,
        request_id=request_id,
    )
    i = lab.launch(e, "demo", req)
    await e.schedule(i)
    model = reg.fetch(e, ns, "model", i, 1)
    digest = model["digest"]

    def change(action, **kw):
        return release.transition(e, "demo", i, action, digest, **kw)

    with pytest.raises(ValueError):
        change("activate", confirmed=True)
    with pytest.raises(ValueError):
        release.evaluate(e, "demo", i, name, 1)
    test, evaluation = independent(e, "external", 0)
    return i, test, req, evaluation


def independent(e, name, offset):
    test = b"\n".join(
        reg.encode(
            {
                "split": "test",
                "group": name + "_" + str(i),
                "x": [1, 0, 0, 0, i + offset / 10, -i - offset / 10],
                "y": int(i > 0),
            }
        )
        for i in range(-50, 51)
        if abs(i) > 4
    )
    evaluation = reg.ingest(
        e,
        manifest(test, benchmark=CATEGORY, id=name, purposes=["evaluate"]),
        test,
    )
    return test, evaluation


def assess(e, i, dataset):
    plan = release.evaluate(e, "demo", i, dataset, 1, declare=True)
    return release.evaluate(e, "demo", i, dataset, 1, plan=plan["digest"])


async def validated_classifier(e):
    i, test, req, evaluation = await classifier_fixture(e)
    paired = assess(e, i, "external")
    assert paired["status"] == "PASSED" and paired["active_id"] is None
    assert paired["baseline"]["f1"] == 0 and paired["candidate"]["f1"] == 1
    return i, test, req, evaluation


@host
@run
async def test_release(e):
    i, _test, req, evaluation = await validated_classifier(e)
    ns = reg.scope(e, "demo")
    digest = reg.fetch(e, ns, "model", i, 1)["digest"]

    def change(action, **kw):
        return release.transition(e, "demo", i, action, digest, **kw)

    assert change("shadow") == "SHADOW"
    with pytest.raises(ValueError):
        release.predict(e, "demo", "linear", [1, 0, 0, 0, 0, 0])
    key = Ed25519PrivateKey.generate()
    with patch.object(
        release, "reviewer", return_value=key.public_key().public_bytes_raw()
    ):
        statement = release.challenge(ns, reg.fetch(e, ns, "model", i, 1))
        with pytest.raises(InvalidSignature):
            change("approve", signature=key.sign(statement + b"changed"))
        assert change("approve", signature=key.sign(statement)) == "APPROVED"
        with pytest.raises(ValueError):
            change("activate")
        assert change("activate", confirmed=True) == "ACTIVE"
        assert release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["score"] > 0.5
        vectors = [[1, 0, 0, 0, value, -value] for value in (1, -2, 1)]
        assert release.predict_batch(e, "demo", "linear", vectors) == [
            release.predict(e, "demo", "linear", vector) for vector in vectors
        ]
        with pytest.raises(ValueError):
            release.predict_batch(e, "demo", "linear", vectors + [[1, 1, 0, 0, 1, -1]])
        # A reviewer may approve a diagnostic without replacing an active
        # task classifier or invalidating its prior evaluation.
        from .test_lab_diagnostics import fixture as diagnostic_fixture
        from .test_lab_diagnostics import observation

        diagnostic, _ = await diagnostic_fixture(e, key="7")
        artifact = reg.fetch(e, ns, "model", diagnostic, 1)

        def diagnostic_change(action, **kw):
            return release.transition(
                e, "demo", diagnostic, action, artifact["digest"], **kw
            )

        diagnostic_change("shadow")
        signed = key.sign(
            release.challenge(ns, reg.fetch(e, ns, "model", diagnostic, 1))
        )
        diagnostic_change("approve", signature=signed)
        diagnostic_change("activate", confirmed=True)
        assert (
            release.predict(e, "demo", "diag_memory", observation("diag_memory", 101))[
                "model"
            ]
            == diagnostic
        )
        assert release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["model"] == i

        async def promote(index, *, apply=True):
            j = lab.launch(
                e,
                "demo",
                req.model_copy(
                    update={
                        "request_id": index * 32,
                        "seed": int(index),
                        "epochs": int(index),
                    }
                ),
            )
            await e.schedule(j)
            independent(e, "external" + index, int(index))
            report = assess(e, j, "external" + index)
            assert (
                report["active_id"] == i
                and report["candidate"]["loss"] < report["incumbent"]["loss"]
            )
            other = reg.fetch(e, ns, "model", j, 1)["digest"]

            def op(action, **kw):
                return release.transition(e, "demo", j, action, other, **kw)

            assert op("shadow") == "SHADOW"
            snap = reg.fetch(e, ns, "model", j, 1)
            assert len(snap["shadow"]["nonce"]) == 32
            assert (
                snap["shadow"]["nonce"]
                != reg.fetch(e, ns, "model", i, 1)["shadow"]["nonce"]
            )
            signed = key.sign(release.challenge(ns, snap))
            assert op("approve", signature=signed) == "APPROVED"
            if not apply:
                return j, op
            assert op("activate", confirmed=True) == "ACTIVE"
            assert (
                release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["model"] == j
            )
            return j, op

        delayed, later = await promote("4", apply=False)
        _, op = await promote("2")
        with pytest.raises(ValueError, match="active model changed"):
            later("activate", confirmed=True)
        ui = lab_api.view(e, "demo")
        assert (
            next(x for x in ui["models"] if x["id"] == delayed)["eligibility"]
            == "BLOCKED"
        )
        assert (
            next(x for x in ui["comparisons"] if x["model"] == delayed)["reason"]
            == "active_changed"
        )
        with pytest.raises(ValueError):
            later("reassess")
        assert later("reassess", confirmed=True) == "CANDIDATE"
        candidate = reg.fetch(e, ns, "model", delayed, 1)
        assert not {"shadow", "evaluation", "signature", "reviewer"}.intersection(
            candidate
        )
        independent(e, "extra", 1)
        repeated = assess(e, delayed, "extra")
        assert repeated["active_id"] != i and repeated["status"] == "PASSED"
        assert repeated == release.evaluate(e, "demo", delayed, "extra", 1)
        with pytest.raises(ValueError):
            later("activate", confirmed=True)
        assert op("rollback", confirmed=True) == "RETIRED"
        assert release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["model"] == i
        current, op = await promote("3")
        reg.revoke(e, "demo", "external", 1, evaluation["digest"])
        with pytest.raises(ValueError):
            op("rollback", confirmed=True)
        assert (
            release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])["model"]
            == current
        )
        reg.revoke(
            e,
            "demo",
            "external3",
            1,
            reg.fetch(e, ns, "dataset", "external3", 1)["digest"],
        )
        with pytest.raises(ValueError):
            release.predict(e, "demo", "linear", [1, 0, 0, 0, 1, -1])
        item = next(m for m in lab_api.view(e, "demo")["models"] if m["id"] == current)
        assert item["status"] == "ACTIVE" and item["eligibility"] == "BLOCKED"
        assert "signature" not in item and "reviewer" not in item
        assert op("disable", confirmed=True) == "RETIRED"
        assert release.active(e, ns, "linear") is None
        assert (
            release.predict(e, "demo", "diag_memory", observation("diag_memory", 101))[
                "model"
            ]
            == diagnostic
        )

"""Registry metadata only. Never select or process any training examples."""

import json
import time
from unittest.mock import patch

import pytest
from worker import center, pilot_inputs
from worker import lab_registry as reg

from .test_lab_lora import setup
from .test_lab_pilots import CATEGORY, FUSION, holdout
from .test_monitor_history import paired
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def metadata(kind, control=False):
    key = "test" if control else "development"
    stamp = reg.sha(key.encode())
    d = {
        "project": "demo",
        "id": key,
        "version": 1,
        "status": "READY",
        "method": {"A": "linear", "B": "rerank", "C": "lora"}[kind],
        "format": "jsonl",
        "independent": True,
        "consent": True,
        "train": not control,
        "evaluate": True,
        "purposes": ["evaluate"] if control else ["train", "evaluate"],
        "restrictions": "local_only",
        "digest": stamp,
        "source_sha256": stamp,
        "lineage": [stamp],
        "expires": time.time() + 3600,
        "rows": 60,
        "splits": {"train": 0, "validation": 0, "test": 60}
        if control
        else {"train": 40, "validation": 10, "test": 10},
    }
    if kind == "C":
        d.update(
            base={"id": "base", "version": 1, "digest": "a" * 64},
            tokenizer_sha256="b" * 64,
            lora_ready=not control,
            format="token-control-jsonl-v1" if control else "token-pairs-jsonl-v1",
        )
    else:
        d["benchmark"] = dict(CATEGORY if kind == "A" else FUSION)
    return d


def overview(e, *datasets, models=(), **kwargs):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    before = e.db.total_changes
    with patch.object(reg, "read", side_effect=AssertionError("must not access CAS")):
        report = pilot_inputs.view(e, "demo", ns, datasets, models, **kwargs)
    assert e.db.total_changes == before
    assert "owner-grant" not in json.dumps(report)
    for d in datasets:
        assert d["digest"] not in json.dumps(report)
    return report["tracks"]


@pytest.mark.parametrize("kind", ("A", "B"))
def test_independent_inputs_and_rejections(e, kind):
    train, control = metadata(kind), metadata(kind, True)
    result = overview(e, train, control)
    assert (
        result[kind]["pairs"] == 1 and sum(t["control"] for t in result.values()) == 1
    )
    for change in (
        {"consent": False},
        {"independent": False},
        {"evaluate": False},
        {"expires": 0},
        {"status": "REVOKED"},
        {"purposes": ["evaluate", "serve"]},
    ):
        row = overview(e, train, control | change)[kind]
        assert row["pairs"] == 0 and row["excluded"] == 1
    for change in ({"digest": train["digest"]}, {"lineage": [train["source_sha256"]]}):
        row = overview(e, train, control | change)[kind]
        assert row["overlap"] == 1 and row["pairs"] == 0
    count = 59 if kind == "B" else 29
    too_small = control | {
        "rows": count,
        "splits": {"train": 0, "validation": 0, "test": count},
    }
    assert overview(e, train, too_small)[kind]["too_small"] == 1
    assert overview(e, train, control | {"project": "other"})[kind]["control"] == 0


def test_numeric_benchmark_binding_and_exclusions(e):
    train, test = metadata("B"), metadata("B", True)
    for field in ("revision", "features_sha256", "configuration_sha256"):
        control = test | {"benchmark": FUSION | {field: "d" * len(FUSION[field])}}
        assert overview(e, train, control)["B"]["contracts"] == 0
    unrelated = [
        metadata("A") | {"benchmark": CATEGORY | {"target": "context_extract"}},
        metadata("C") | {"method": "dpo"},
        train | {"benchmark": None},
    ]
    assert not any(t["development"] for t in overview(e, *unrelated).values())


def test_candidate_belongs_to_exact_development_version(e):
    train = metadata("A")
    candidate = {
        "status": "CANDIDATE",
        "deployment": "OFFLINE",
        "format": "linear-v1",
        "dataset": train["id"],
        "dataset_version": 1,
        "source": train["digest"],
        "architecture": "linear",
    }
    entries = [
        candidate,
        candidate | {"source": "d" * 64},
        candidate | {"dataset_version": 2},
        candidate | {"status": "ACTIVE"},
        candidate | {"architecture": "dpo"},
    ]
    assert overview(e, train, models=entries)["A"]["candidates"] == 1
    assert overview(e, train | {"train": False}, models=entries)["A"]["candidates"] == 0


def test_lora_plans_are_not_available_pairs(e):
    train, test = metadata("C"), metadata("C", True)
    assert overview(e, train | {"lora_ready": False}, test)["C"]["runtime_missing"] == 1
    plans = [{"status": "READY"}, {"status": "RECORDED"}, {"status": "HISTORICAL"}]
    bound = overview(e, train, test, adapters=plans)["C"]
    assert (
        bound["pairs"] == 0
        and bound["registered"] == bound["recorded"] == bound["other_plans"] == 1
    )
    new = train | {"version": 2, "digest": "f" * 64}
    row = overview(
        e, train | {"status": "REVOKED"}, new, test, adapters=[{"status": "BLOCKED"}]
    )["C"]
    assert row["development"] == row["control"] == row["other_plans"] == 1
    assert row["pairs"] == row["registered"] == row["recorded"] == 0


@pytest.mark.parametrize("kind", ("A", "B"))
def test_active_model_requires_the_same_independent_control(e, kind):
    train, test = metadata(kind), metadata(kind, True)
    base = train | {
        "id": "previous",
        "digest": "c" * 64,
        "purposes": ["train", "evaluate", "serve"],
    }
    active = {
        base["method"]: {
            "dataset": "previous",
            "dataset_version": 1,
            "source": "c" * 64,
            "architecture": base["method"],
        }
    }

    def report(*other):
        return overview(e, train, test, *other, active=active)[kind]

    assert report(base)["pairs"] == 2
    assert report()["active_mismatch"] == 1
    for change in (
        {"purposes": ["train", "evaluate"]},
        {"benchmark": base["benchmark"] | {"revision": "d" * 40}},
        {"lineage": [test["source_sha256"]]},
        {"status": "REVOKED"},
        {"digest": "e" * 64},
    ):
        row = report(base | change)
        assert not row["pairs"] and row["active_mismatch"] >= 1


def test_incomplete_metadata_cannot_break_summary(e):
    a = metadata("A")
    rows = overview(
        e,
        a | {"benchmark": {"target": CATEGORY["target"]}},
        a | {"splits": None},
        a | {"benchmark": "broken"},
        a,
    )
    assert rows["A"]["excluded"] == 2 and rows["A"]["development"] == 1


def test_registry_limit_and_foreign_scope(e):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")

    def put(scope, n):
        e.db.execute(
            "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
            (scope, "dataset", str(n), 1, "f" * 64, "{}"),
        )

    for i in range(100):
        put(ns, i)
    put("foreign", 101)

    def report():
        return pilot_inputs.view(e, "demo", ns, reg.entries(e, ns, "dataset"), [])

    assert not report()["partial"]
    put(ns, 101)
    assert report()["partial"]


@run
async def test_live_registry_auth_revoke_and_no_writes(e):
    _, train = setup(e)
    holdout(e, 30)
    app = center.app_for(e)
    async with paired(e, app, "read") as c:
        assert (await c.get("/api/lab/demo")).status_code == 403
    async with paired(e, app, "control") as c:

        async def report():
            reply = await c.get("/api/lab/demo")
            assert reply.status_code == 200
            return reply.json()["pilot_inputs"]["tracks"]

        before = e.db.total_changes
        rows = await report()
        assert rows["C"]["development"] == rows["B"]["control"] == 1
        assert e.db.total_changes == before
        reg.revoke(e, "demo", train["id"], 1, train["digest"])
        rows = await report()
        assert rows["C"]["development"] == 0 and rows["C"]["excluded"] == 1
        assert rows["B"]["control"] == 1


@pytest.mark.parametrize("kind", ("A", "B"))
def test_confirmation_inventory_does_not_consume_controls(e, kind):
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger

    dev, control = metadata(kind), metadata(kind, True)
    method = control["method"]

    def summary():
        row = overview(e, dev, control)[kind]
        assert row["pairs"] == 1
        return row["confirmation"]

    assert summary() == {
        "history": "PENDING",
        "reserved": 0,
        "exposed": 0,
        "unchecked": 1,
        "clear": 0,
        "exploratory_only": int(kind == "B"),
    }
    ns = reg.scope(e, "demo")
    ledger.prepare(e, "demo", ns, method)
    tags = trial.tokens(ns, control, []) + [trial.marker(control)]
    with e.transaction():
        trial.claim(e, "other", tags, "other-trial", exclusive=True)
    assert summary()["clear"] == 1
    with e.transaction():
        trial.claim(e, ns, tags, "another-plan", exclusive=True)
    assert summary()["reserved"] == 1
    # Another input with only its source lineage in common remains ineligible.
    control.update(digest="a" * 64, source_sha256="b" * 64)
    assert summary()["reserved"] == 1
    control["lineage"] = ["c" * 64]
    assert summary()["clear"] == 1
    with e.transaction():
        e.db.execute(
            "INSERT INTO lab_exposure_pending VALUES(?,?,?,?,?)",
            (ns, method, "dataset", "unseen", 1),
        )
    assert summary()["unchecked"] == 1
    with e.transaction():
        trial.expose(e, ns, control, [])
    assert summary()["exposed"] == 1
    assert summary()["clear"] == 0


@pytest.mark.parametrize("kind", ("A", "B", "C"))
def test_legacy_restriction_only_applies_to_new_reservations(e, kind):
    from worker import adapter_data
    from worker import classifier_trial as trial

    dev, control = metadata(kind), metadata(kind, True)
    overview(e, dev, control)
    ns = reg.scope(e, "demo")
    fence = (
        adapter_data.UNCERTAIN
        if kind == "C"
        else trial.prefix(control) + "legacy-unknown"
    )
    with e.transaction():
        trial.claim(e, ns, [fence], trial.EXPOSED)
    row = overview(e, dev, control, adapters=[{"status": "READY"}])[kind]
    assert row["confirmation"]["history"] == "BLOCKED"
    assert row["confirmation"]["unchecked"] == row["pairs"]
    assert row["registered"] == int(kind == "C")


def test_pair_counts_per_development_version_and_single_lookup(e):
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger

    dev, control = metadata("B"), metadata("B", True)
    second = dev | {"id": "second", "purposes": [*dev["purposes"], "serve"]}
    overview(e, dev)
    ns = reg.scope(e, "demo")
    ledger.prepare(e, "demo", ns, "rerank")
    with e.transaction():
        trial.claim(
            e, ns, [ledger._measured("rerank", control["digest"])], trial.EXPOSED
        )
    others = [
        control | {"id": str(i), "digest": reg.sha(str(i).encode())} for i in range(90)
    ]
    lookups = []
    e.db.set_trace_callback(
        lambda s: lookups.append(1) if "FROM lab_holdouts" in s else None
    )
    try:
        row = overview(e, dev, second, control, *others)["B"]
    finally:
        e.db.set_trace_callback(None)
    assert len(lookups) <= 3
    assert row["pairs"] == 182
    assert row["confirmation"] == {
        "history": "CURRENT",
        "reserved": 0,
        "exposed": 2,
        "unchecked": 0,
        "clear": 180,
        "exploratory_only": 91,
    }

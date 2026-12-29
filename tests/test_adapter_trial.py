"""Offline arithmetic-only checks. No project examples or generated training material."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import adapter_data as controls
from worker import adapter_trial as trial
from worker import lab_api, lab_backup, lab_jobs, lab_release
from worker import lab_lora_data as data
from worker import lab_lora_env as env
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_lora import request, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host

sealed = pytest.mark.skipif(
    not os.environ.get("LAB_TEST_RUNTIME"), reason="requires sealed CPU runtime"
)


def control(d, raw=None, name="independent"):
    if raw is None:
        raw = b"\n".join(
            reg.encode(
                {
                    "split": "test",
                    "group": "x" + str(i),
                    "prompt": [i, 3],
                    "target": [2, 1],
                }
            )
            for i in range(4, 8)
        )
    meta = controls.Control.model_validate(
        {k: d[k] for k in data.Holdout.model_fields}
        | {
            "format": controls.FORMAT,
            "id": name,
            "purposes": ["evaluate"],
            "source_sha256": reg.sha(raw),
            "lineage": [reg.sha(raw)],
            "base": d["base"],
            "tokenizer_sha256": d["tokenizer_sha256"],
            "task_spec_sha256": "a" * 64,
        }
    )
    return meta, raw


async def trained(e):
    e.cfg.task_timeout = 120
    ref, d = setup(e)
    job = lab_jobs.launch(e, "demo", request(ref, d).model_copy(update={"epochs": 1}))
    await e.schedule(job)
    t = lab_jobs.get(e, job)
    assert t["status"] == "COMPLETED", t["reason"]
    return job, d


@host
@sealed
def test_real_driver(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(exercise(e))


async def exercise(e):
    job, d = await trained(e)
    ns = reg.scope(e, "demo")
    meta, raw = control(d)
    before = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "before")}),
        e.cwd,
    )
    e.db.backup(before.db)
    lab_backup.verify(e, before.root)
    entry = trial.register(e, "demo", job, meta, raw)
    assert entry == trial.register(e, "demo", job, meta, raw)
    assert lab_api.view(e, "demo")["adapter_trials"] == [entry]
    assert not reg.permissions(reg.fetch(e, ns, "dataset", meta.id, 1))["train"]
    with pytest.raises(ValueError):
        await trial.run(e, "demo", "a" * 64)
    with pytest.raises(ValueError):
        trial.register(e, "demo", job, meta.model_copy(update={"id": "alias"}), raw)
    result = await trial.run(e, "demo", entry["digest"])
    assert result["outcome"] == "INCONCLUSIVE"
    try:
        lab_backup.restrict_restored(e, before)
        with pytest.raises(ValueError, match="already exposed"):
            trial.register(before, "demo", job, meta, raw)
        with pytest.raises(ValueError, match="already exposed"):
            trial.register(
                before, "demo", job, meta.model_copy(update={"id": "alias"}), raw
            )
    finally:
        before.db.close()
    print("measured", result["measurements"], result["sandbox_ns"])
    for arm in ("baseline", "candidate"):
        assert result["measurements"][arm]["nll"] > 0
    assert not e.db.execute(
        "SELECT 1 FROM units UNION ALL SELECT 1 FROM lab_workloads"
    ).fetchone()
    m = reg.fetch(e, ns, "model", job, 1)
    assert m["status"] == "CANDIDATE" and m["deployment"] == "OFFLINE"
    with pytest.raises(ValueError, match="offline"):
        lab_release.eligible(e, "demo", m)
    with patch.object(trial, "execute", side_effect=AssertionError):
        assert result == await trial.run(e, "demo", entry["digest"])
    card = trial.inspect_trial(e, "demo", ns, entry["id"], full=True)
    assert card["result"]["outcome"] == "INCONCLUSIVE"
    stats = lab_api.view(e, "demo")["training_costs"][job]
    assert stats["import_ms"] > 0 and stats["prep_ms"] > 0
    assert len(stats["reports"]) == 1
    cost = stats["reports"][0]
    assert cost["elapsed_ms"] == result["measurements"]["elapsed_ns"] / 1e6
    assert cost["sandbox_ms"] == result["sandbox_ns"] / 1e6
    assert cost["cpu_ms"] == result["measurements"]["cpu_ns"] / 1e6
    assert cost["peak_bytes"] == result["measurements"]["peak_bytes"]
    print("adapter timing", stats)
    clone = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "after")}), e.cwd
    )
    try:
        e.db.backup(clone.db)
        lab_backup.verify(e, clone.root)
        lab_backup.restrict_restored(e, clone)
        assert trial.inspect_trial(
            clone, "demo", ns, entry["id"], full=True
        ) == card | {"status": "HISTORICAL"}
        assert not lab_api.view(clone, "demo")["training_costs"][job]["reports"]
        with pytest.raises(ValueError):
            await trial.run(clone, "demo", entry["digest"])
    finally:
        clone.db.close()
    reg.revoke(e, "demo", meta.id, 1, entry["test_digest"])
    assert trial.public(e, "demo", ns) == [{"id": entry["id"], "status": "BLOCKED"}]
    assert not lab_api.view(e, "demo")["training_costs"][job]["reports"]
    with pytest.raises(ValueError):
        await trial.run(e, "demo", entry["digest"])


def test_rejected_controls(e):
    _, d = setup(e)
    ns = reg.scope(e, "demo")
    meta, raw = control(d)
    b = data.base(e, ns, meta.base.model_dump())
    for change in (
        {"privacy_reviewed": False},
        {"tokenizer_sha256": "a" * 64},
        {"license": "unknown"},
        {"lineage": [b["digest"]]},
        {"consent": False},
    ):
        with pytest.raises(ValueError):
            controls.authorize(meta.model_copy(update=change), b)
    with pytest.raises(ValueError):
        data.pairs(
            raw.replace(b'"test"', b'"train"'), b["architecture"], evaluation_only=True
        )
    with pytest.raises(ValueError):
        controls.Control.model_validate(
            meta.model_dump() | {"purposes": ["evaluate", "train"]}
        )
    with pytest.raises(ValueError):
        controls.validate([["test", "a", [1], [2]]] * 257, b["architecture"])


@pytest.mark.parametrize("reverse", [False, True])
def test_shifted_target_and_legacy(e, reverse):
    _, d = setup(e)
    ns = reg.scope(e, "demo")
    train = [["train", "first", [1], [2, 3, 4]]]
    controlrows = [["test", "second", [1, 2], [3]]]
    other = d | {"digest": "1" * 64, "source_sha256": "2" * 64, "lineage": ["3" * 64]}
    assert set(controls.tags(ns, d, train)) & set(controls.tags(ns, other, controlrows))
    assert not set(controls.tags(ns, d, train)) & set(
        controls.tags("different", other, controlrows)
    )
    with e.transaction():
        if reverse:
            controls.reserve(e, ns, other, controlrows, "k")
            with pytest.raises(ValueError):
                controls.expose(e, ns, d, train)
        else:
            controls.expose(e, ns, d, train)
            with pytest.raises(ValueError):
                controls.reserve(e, ns, other, controlrows, "k")
    e.db.execute("DELETE FROM lab_holdouts WHERE scope=?", (ns,))
    with e.transaction(), pytest.raises(ValueError, match="already exposed"):
        controls.reserve(e, ns, other, [["test", "x", [0, 1], [7]]], "k")


def test_backfill_counts_untagged_only(e):
    _, d = setup(e)
    ns = reg.scope(e, "demo")
    with e.transaction():
        e.db.executemany(
            "INSERT INTO lab_objects VALUES(?, 'dataset', ?,1,?,?)",
            [
                (
                    ns,
                    f"alias{i}",
                    d["digest"],
                    reg.encode(d | {"id": f"alias{i}"}).decode(),
                )
                for i in range(513)
            ],
        )
        controls.backfill(e, ns, e)


def test_verdict():
    a = trial.Arm(nll=3.0, correct=28, greedy_correct=28, exact=28, greedy_ns=50)
    b = trial.Arm(nll=2.9, correct=29, greedy_correct=29, exact=29, greedy_ns=50)
    s = trial.Sample(
        baseline=a,
        candidate=b,
        repeat_exact=25,
        wins=1,
        regressions=0,
        cpu_ns=300,
        elapsed_ns=300,
        peak_bytes=None,
        samples=30,
        tokens=30,
    )
    p = {"groups": 30, "tokens": 30, "samples": 30}
    assert trial.verdict(p, s) == "MET"
    assert trial.verdict(p | {"groups": 29}, s) == "INCONCLUSIVE"
    assert (
        trial.verdict(p, s.model_copy(update={"wins": 2, "regressions": 1}))
        == "NOT_MET"
    )
    assert trial.verdict(p, s.model_copy(update={"repeat_exact": 30})) == "NOT_MET"
    for update in (
        {"wins": 2},
        {"tokens": 31},
        {"elapsed_ns": 2},
        {"repeat_exact": 31},
    ):
        with pytest.raises(ValueError):
            trial.verdict(p, s.model_copy(update=update))


@host
@sealed
def test_driver_parity(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(parity(e))


async def parity(e):
    import base64

    from worker import lab_workloads

    job, d = await trained(e)
    ns = reg.scope(e, "demo")
    t = lab_jobs.get(e, job)
    trained_weights = trial.artifact(e, ns, t, reg.fetch(e, ns, "model", job, 1))
    rows = [r for r in json.loads(reg.read(e.root, ns, d["digest"])) if r[0] == "test"]
    for weights in (
        trained_weights,
        base64.b64encode(bytes(4 * t["parameters"])).decode(),
    ):
        with (
            e.lock("capacity"),
            e.lock("slot-0"),
            lab_workloads.worker(
                e, "slot-0", "a" * 32, "BENCHMARK", external_project="demo"
            ),
        ):
            s, _ = await trial.execute(
                e, t, weights, rows, lambda: True, reg.sha(trial.DRIVER.read_bytes())
            )
        assert s.baseline.nll / s.tokens == pytest.approx(
            t["metrics"]["baseline_loss"], abs=1e-6
        )
        if weights == trained_weights:
            assert s.candidate.nll / s.tokens == pytest.approx(
                t["metrics"]["loss"], abs=1e-6
            )
            assert s.candidate.correct / s.tokens == t["metrics"]["token_accuracy"]
        else:
            assert s.baseline.model_dump(
                exclude={"greedy_ns"}
            ) == s.candidate.model_dump(exclude={"greedy_ns"})


@host
@sealed
def test_mode_switch_and_revocation(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(revocation(e))


async def revocation(e):
    from worker import lab_capacity

    job, d = await trained(e)
    ns = reg.scope(e, "demo")
    meta, raw = control(d)
    for change in ({"lineage": [d["source_sha256"]]}, {"source_sha256": "0" * 64}):
        with pytest.raises(ValueError):
            trial.register(e, "demo", job, meta.model_copy(update=change), raw)
    plan = trial.register(e, "demo", job, meta, raw)

    async def mode(*_):
        lab_capacity.configure(e, "BATTERY_SAVER", False)

    with (
        patch.object(trial.lab_lora, "prepare", side_effect=mode),
        patch.object(trial, "execute", side_effect=AssertionError),
        pytest.raises(ValueError, match="reservation lost"),
    ):
        await trial.run(e, "demo", plan["digest"])
    assert trial.public(e, "demo", ns) == [plan]
    lab_capacity.configure(e, "DEVELOPMENT", False)
    execute = trial.execute

    async def revoke(*args):
        with pytest.raises(ValueError, match="busy"):
            await trial.run(e, "demo", plan["digest"])
        result = await execute(*args)
        reg.revoke(e, "demo", meta.id, meta.version, plan["test_digest"])
        return result

    with patch.object(trial, "execute", side_effect=revoke), pytest.raises(ValueError):
        await trial.run(e, "demo", plan["digest"])
    assert trial.load(e, ns, plan["id"])[1]["status"] == "INTERRUPTED"
    assert not reg.entries(e, ns, trial.REPORT)
    assert not e.db.execute(
        "SELECT 1 FROM units UNION ALL SELECT 1 FROM lab_workloads"
    ).fetchone()


def test_denied_import_does_not_store_tokens(e):
    _, d = setup(e)
    ns = reg.scope(e, "demo")
    meta, raw = control(d)
    arch = data.base(e, ns, d["base"])["architecture"]
    rows = data.pairs(raw, arch, evaluation_only=True)
    with e.transaction():
        controls.reserve(
            e,
            ns,
            meta.model_dump() | {"digest": trial.digest(rows), "method": "lora"},
            rows,
            "test",
        )
    # Substitute a held-out prompt for one existing arithmetic input.
    training = json.loads(reg.read(e.root, ns, d["digest"]))
    training[0][2] = rows[0][2]
    buf = b"\n".join(
        reg.encode({"split": s, "group": str(i), "prompt": p, "target": v})
        for i, (s, _, p, v) in enumerate(training)
    )
    changed = data.Dataset.model_validate(
        {k: d[k] for k in data.Dataset.model_fields}
        | {"id": "overlap", "source_sha256": reg.sha(buf)}
    )
    path = reg.path_for(e.root, ns, trial.digest(data.pairs(buf, arch)))
    assert not path.exists()
    with pytest.raises(ValueError, match="already exposed"):
        data.import_data(e, changed, buf)
    assert not path.exists()


@host
@sealed
def test_cli_and_interrupted(e, capsys):
    from worker import policy

    with (
        patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])),
        patch.object(policy, "load", return_value=e.cfg),
        patch.object(lab_jobs, "load", return_value=e.cfg),
    ):
        job, d = asyncio.run(trained(e))
        meta, raw = control(d)
        folder = e.root.parent
        source = folder / "numeric.jsonl"
        spec = folder / "permissions.json"
        source.write_bytes(raw)
        spec.write_bytes(reg.encode(meta.model_dump()))

        def cli(*args):
            with patch("sys.argv", ["adapter_trial", "demo", *args]):
                trial.main()
            return json.loads(capsys.readouterr().out)

        entry = cli("plan", job, str(spec), str(source), "--attest-independent-rights")
        assert cli("verify", entry["id"]) == entry
        with (
            patch.object(trial, "execute", side_effect=TimeoutError),
            pytest.raises(SystemExit),
        ):
            cli("run", "--plan", entry["digest"])
        capsys.readouterr()
        assert cli("verify", entry["id"])["status"] == "INTERRUPTED"
        stats = lab_api.view(e, "demo")["training_costs"][job]
        assert stats["unresolved"] == 1 and not stats["reports"]
        with (
            patch.object(trial, "execute", side_effect=AssertionError) as spy,
            pytest.raises(ValueError, match="consumed"),
        ):
            asyncio.run(trial.run(e, "demo", entry["digest"]))
        spy.assert_not_called()

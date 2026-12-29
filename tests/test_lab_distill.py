"""Offline integer and tensor contract tests. No real teacher, texts or model data."""

import asyncio
import base64
import json
import math
import os
import struct
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from worker import lab_api, lab_backup, lab_release
from worker import lab_distill as kd
from worker import lab_jobs as jobs
from worker import lab_lora_data as data
from worker import lab_lora_env as env
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_jobs import change
from .test_lab_lora import request, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


def register_fixture(e, source, /, **flags):
    blob = e.cwd.parent / "matrix.bin"
    grant = e.cwd.parent / "fixture-only.txt"
    blob.write_bytes(bytes(range(64)))
    grant.write_bytes(b"arithmetic unit test only")
    for p in (blob, grant):
        p.chmod(0o600)
    fp = reg.sha(blob.read_bytes())
    meta = kd.Teacher.model_validate(
        {k: source[k] for k in data.Provenance.model_fields}
        | {
            "id": "matrix",
            "source_sha256": fp,
            "source": "local",
            "lineage": [fp],
            "terms_sha256": reg.sha(grant.read_bytes()),
            "tokenizer_sha256": source["tokenizer_sha256"],
            "vocab": 8,
            "no_cloud_derivatives": True,
            "permits_distillation": True,
            "permitted_targets": ["offline_response", "offline_logits"],
        }
        | flags
    )
    return kd.register(e, meta, blob, grant)


def fixture_inputs(source, teacher, *, dense=False, shift=0):
    # Reuse the arithmetic SFT fixture with a separate control file.
    samples = [
        {"split": split, "group": str(i), "prompt": [i, 1], "target": [2, 1]}
        for i, split in enumerate(("train", "train", "validation", "test"))
    ]
    if dense:
        for i, row in enumerate(samples[:2]):
            values = [float((n + i) % 5 + shift) for n in range(16)]
            row["logits_f32le"] = base64.b64encode(
                struct.pack("<16f", *values)
            ).decode()
    train = b"\n".join(map(reg.encode, samples[:2]))
    hold = b"\n".join(map(reg.encode, samples[2:]))
    independent = {k: source[k] for k in data.Provenance.model_fields} | {
        "id": "independent",
        "source_sha256": reg.sha(hold),
        "lineage": [reg.sha(hold)],
        "purposes": ["evaluate"],
        "privacy_reviewed": True,
        "split_reviewed": True,
    }
    meta = data.DistillationDataset.model_validate(
        {k: source[k] for k in data.DatasetSource.model_fields}
        | {
            "teacher": {k: teacher[k] for k in data.Ref.model_fields},
            "holdout": independent,
            "id": "z-logits" + str(shift) if dense else "z-responses",
            "format": "token-distillation-jsonl-v1",
            "training_source": "local_teacher",
            "lineage": [teacher["source_sha256"], teacher["digest"]],
            "source_sha256": reg.sha(train),
            "targets": "offline_logits" if dense else "offline_response",
            "permits_distillation": True,
            "alignment_reviewed": True,
            "safety_reviewed": True,
        }
    )
    return meta, train, hold


def dataset(e, source, teacher, **kw):
    meta, train, hold = fixture_inputs(source, teacher, **kw)
    obj = data.import_data(e, meta, train, holdout=hold)
    assert obj["status"] == "READY"
    return obj


def operation(ref, d):
    req = request(ref, d).model_dump()
    req["method"] = "distillation"
    req["adapter"]["distillation"] = {
        "teacher": d["teacher"],
        "targets": d["targets"],
        "temperature": 2.0 if d["targets"] == "offline_logits" else None,
    }
    return jobs.Start.model_validate(req)


@pytest.mark.parametrize(
    "bad",
    [
        {"no_cloud_derivatives": False},
        {"author": "codex"},
        {"permits_distillation": False},
        {"terms_sha256": "a" * 64},
        {"source_sha256": "a" * 64},
        {"source": "cloud"},
        {"expires": 1},
    ],
)
def test_unverified_teacher(e, bad):
    _, source = setup(e)
    with pytest.raises(ValueError):
        register_fixture(e, source, **bad)
    assert not reg.entries(e, reg.scope(e, "demo"), "teacher")


@pytest.mark.parametrize(
    "flags",
    [
        {"vocab": 9},
        {"tokenizer_sha256": "d" * 64},
        {"permitted_targets": ["offline_response"]},
    ],
)
def test_compatibility(e, flags):
    _, source = setup(e)
    meta, train, hold = fixture_inputs(
        source, register_fixture(e, source, **flags), dense=True
    )
    obj = data.import_data(e, meta, train, holdout=hold)
    assert obj["status"] == "QUARANTINED" and not obj["rows"]


@pytest.mark.parametrize(
    "fault",
    [
        "lineage",
        "overlap",
        "prompt",
        "bad_split",
        "token",
        "logit",
        "size",
        "nan",
        "rights",
        "budget",
        "group",
        "safety",
    ],
)
def test_negative_examples(e, fault):
    _, source = setup(e)
    teacher = register_fixture(e, source)
    m, train, hold = fixture_inputs(source, teacher, dense=True)
    a, b = map(json.loads, train.splitlines())
    v, t = map(json.loads, hold.splitlines())
    if fault == "lineage":
        m.lineage = [teacher["digest"]]
    elif fault == "overlap":
        m.holdout.lineage = [teacher["source_sha256"]]
    elif fault == "prompt":
        v["prompt"] = a["prompt"]
    elif fault == "group":
        t["group"] = b["group"]
    elif fault == "bad_split":
        v["split"] = "train"
    elif fault == "logit":
        t["logits_f32le"] = a["logits_f32le"]
    elif fault == "size":
        a["logits_f32le"] = "AAAA"
    elif fault == "nan":
        a["logits_f32le"] = base64.b64encode(
            struct.pack("<16f", *([math.nan] * 16))
        ).decode()
    elif fault == "token":
        b["target"] = [4, 8]
    elif fault == "rights":
        m.holdout.consent = False
    elif fault == "safety":
        m.safety_reviewed = False
    train = b"\n".join(map(reg.encode, [a, b]))
    hold = b"\n".join(map(reg.encode, [v, t]))
    m.source_sha256 = reg.sha(train)
    m.holdout.source_sha256 = reg.sha(hold)
    with patch.object(kd, "CELL_LIMIT", 31 if fault == "budget" else kd.CELL_LIMIT):
        obj = data.import_data(e, m, train, holdout=hold)
    assert obj["status"] == "QUARANTINED" and not obj["rows"]


@host
def test_grant_replay_and_backup(e):
    ref, source = setup(e)
    teacher = register_fixture(e, source)
    d = dataset(e, source, teacher, dense=True)
    req = operation(ref, d)
    o = req.adapter.distillation
    with pytest.raises(ValidationError):
        kd.Options.model_validate(o.model_dump() | {"temperature": math.inf})
    with patch.object(env, "stamp", return_value="e" * 64):
        for opt in (
            None,
            o.model_copy(update={"targets": "offline_response", "temperature": None}),
            o.model_copy(update={"temperature": None}),
            o.model_copy(update={"teacher": ref}),
        ):
            with pytest.raises(ValueError):
                jobs.launch(
                    e,
                    "demo",
                    req.model_copy(
                        update={
                            "adapter": req.adapter.model_copy(
                                update={"distillation": opt}
                            )
                        }
                    ),
                )
        i = jobs.launch(e, "demo", req)
        assert i == jobs.launch(e, "demo", req)
        change(e, i, "pause")
        with (
            patch.object(env, "stamp", return_value="f" * 64),
            pytest.raises(ValueError, match="inputs changed"),
        ):
            change(e, i, "resume")
        assert jobs.get(e, i)["status"] == "PAUSED"
        assert lab_backup.verify(e) >= 4
        backup = Engine(
            e.cfg.model_copy(update={"workspace_root": str(e.cwd.parent / "snapshot")}),
            e.cwd,
        )
        e.db.backup(backup.db)
        kd.revoke(e, "demo", o.teacher)
        lab_backup.restrict_restored(e, backup)
        assert (
            reg.fetch(backup, reg.scope(e, "demo"), "teacher", "matrix", 1)["status"]
            == "REVOKED"
        )
        with pytest.raises(ValueError):
            change(e, i, "resume")
        view = lab_api.view(e, "demo")
        assert view["teachers"][0]["status"] == "REVOKED"
        item = next(item for item in view["datasets"] if item["id"] == d["id"])
        assert not item["lora_ready"] and not item["train"] and not item["evaluate"]
        assert item["reason"] == "invalid_training_grants"
        assert "logits_f32le" not in repr(view)


@host
@pytest.mark.skipif(
    not os.environ.get("LAB_TEST_RUNTIME"), reason="requires sealed CPU wheels"
)
def test_cpu(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(exercise(e))


async def exercise(e):
    e.cfg.task_timeout = 120
    ref, source = setup(e)
    teacher = register_fixture(e, source)
    models = []
    for index, (dense, shift) in enumerate(((False, 0), (True, 0), (True, 12)), 1):
        d = dataset(e, source, teacher, dense=dense, shift=shift)
        req = operation(ref, d).model_copy(
            update={"epochs": 1, "request_id": str(index) * 32}
        )
        i = jobs.launch(e, "demo", req)
        await e.schedule(i)
        t = jobs.get(e, i)
        assert t["status"] == "COMPLETED", t["reason"]
        h = t["history"][0]
        assert h["target_tokens"] == 4 and h["loss"] > 0
        assert t["metrics"]["baseline_loss"] > 0
        model = reg.fetch(e, t["scope"], "model", i, 1)
        assert model["distillation"]["teacher"] == d["teacher"]
        with pytest.raises(ValueError, match="offline"):
            lab_release.eligible(e, "demo", model)
        obj = json.loads(reg.read(e.root, t["scope"], model["digest"]))
        weights = struct.unpack("<32f", base64.b64decode(obj["weights"]))
        assert any(weights[8:16]) and any(weights[24:])
        models.append((weights, t["metrics"], h["loss"]))
        print(d["targets"], h["ram_mb"], h["seconds"])
    assert models[0][0] != models[1][0]
    assert models[1][0] == pytest.approx(models[2][0], abs=1e-10)
    assert models[1][1] == models[2][1] and models[1][2] == pytest.approx(models[2][2])
    old = jobs.epoch

    async def revoke(*args):
        result = await old(*args)
        kd.revoke(e, "demo", req.adapter.distillation.teacher)
        return result

    with patch.object(jobs, "epoch", side_effect=revoke):
        i = jobs.launch(e, "demo", req.model_copy(update={"request_id": "9" * 32}))
        await e.schedule(i)
    assert jobs.get(e, i)["status"] == "FAILED"
    assert not e.db.execute(
        "SELECT 1 FROM lab_objects WHERE kind='model' AND id=?", (i,)
    ).fetchone()
    assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()


def test_cli_attestation_revoke_and_scope(e, capsys):
    from worker import policy

    _, source = setup(e)
    initial = register_fixture(e, source)
    meta = {k: initial[k] for k in kd.Teacher.model_fields}
    meta.update(id="other", license="Apache-2.0", origin="independent_open")
    root = e.cwd.parent

    def write(name, raw):
        path = root / name
        path.write_bytes(raw)
        path.chmod(0o600)
        return str(path)

    def run(*argv):
        with (
            patch.object(policy, "load", return_value=e.cfg),
            patch("sys.argv", ["lab_distill", *argv]),
        ):
            kd.main()

    manifest = write("teacher.json", reg.encode(meta))
    args = (
        "teacher",
        manifest,
        str(root / "matrix.bin"),
        str(root / "fixture-only.txt"),
    )
    with pytest.raises(SystemExit):
        run(*args)
    assert not capsys.readouterr().out
    run(*args, "--attest-independent-rights")
    row = json.loads(capsys.readouterr().out)
    assert row["status"] == "READY" and set(row) == {
        "id",
        "version",
        "digest",
        "status",
    }
    ns = reg.scope(e, "demo")
    teacher = reg.fetch(e, ns, "teacher", "other", 1)
    assert teacher["digest"] == row["digest"] != teacher["source_sha256"]
    with pytest.raises(ValueError):
        kd.resolve(
            e, "a" * 64, data.Ref(**{k: teacher[k] for k in data.Ref.model_fields})
        )
    m, train, hold = fixture_inputs(source, teacher)
    run(
        "dataset",
        write("training.json", reg.encode(m.model_dump())),
        write("train.jsonl", train),
        write("holdout.jsonl", hold),
        "--attest-independent-rights",
    )
    assert json.loads(capsys.readouterr().out)["status"] == "READY"
    run("revoke-teacher", manifest)
    assert reg.fetch(e, ns, "teacher", "other", 1)["status"] == "REVOKED"
    assert reg.fetch(e, ns, "teacher", "matrix", 1)["status"] == "READY"


def test_invalid_license_or_teacher_corruption(e):
    _, source = setup(e)
    teacher = register_fixture(e, source, license="MIT")
    m, train, hold = fixture_inputs(source, teacher)
    m.license = "MIT"
    assert data.import_data(e, m, train, holdout=hold)["status"] == "QUARANTINED"
    ns = reg.scope(e, "demo")
    reg.path_for(e.root, ns, teacher["digest"]).write_bytes(b"{}")
    assert kd.summary(e, ns, teacher)["status"] == "BLOCKED"


@host
@pytest.mark.skipif(
    not os.environ.get("LAB_TEST_RUNTIME"), reason="requires sealed CPU wheels"
)
def test_uniform_student_kl(e):
    # A zero embedding table yields a uniform student and zero adapter gradient.
    from . import test_lab_lora

    def zeros(arch):
        buf = weights(arch)
        stop = 8 + int.from_bytes(buf[:8], "little")
        return buf[:stop] + bytes(len(buf) - stop)

    weights = test_lab_lora.weights
    with patch.object(test_lab_lora, "weights", side_effect=zeros):
        ref, source = setup(e)
    teacher = register_fixture(e, source)
    d = dataset(e, source, teacher, dense=True)
    req = operation(ref, d).model_copy(update={"epochs": 1})
    e.cfg.task_timeout = 120
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        i = jobs.launch(e, "demo", req)
        asyncio.run(e.schedule(i))
    t = jobs.get(e, i)
    assert t["status"] == "COMPLETED"
    # Independent reference, T=2 and four supervised positions.
    expected = 0
    for i in range(2):
        for off in (0, 8):
            values = [math.exp(((k + i) % 5) / 2) for k in range(off, off + 8)]
            probabilities = [x / sum(values) for x in values]
            expected += sum(x * math.log(8 * x) for x in probabilities)
    assert t["history"][0]["loss"] == pytest.approx(expected, abs=1e-10)
    assert t["metrics"]["loss"] == pytest.approx(math.log(8))

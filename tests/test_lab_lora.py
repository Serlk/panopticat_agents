"""Static arithmetic fixtures, never project content or real training material."""

import asyncio
import base64
import json
import math
import os
import struct
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import lab_api, lab_backup, lab_release
from worker import lab_jobs as jobs
from worker import lab_lora as lora
from worker import lab_lora_data as data
from worker import lab_lora_env as env
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_jobs import change
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


def weights(arch):
    buf = bytearray()
    header = {}
    for name, shape in data.expected(arch).items():
        n = math.prod(shape)
        start = len(buf)
        if n > 10000:
            buf.extend(bytes(4 * n))
        else:
            values = [
                1.0
                if ".ln_" in name and name.endswith(".weight")
                else ((i * i + 3 * i + 1) % 17 - 8) / 31
                for i in range(n)
            ]
            buf.extend(struct.pack(f"<{n}f", *values))
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(buf)],
        }
    h = reg.encode(header)
    h += b" " * (-len(h) % 8)
    return len(h).to_bytes(8, "little") + h + buf


def setup(e, *, width=4, vocab=8, name="fixture", **flags):
    e.register(e.cwd, "demo")
    a = data.Architecture(
        hidden=width,
        heads=2,
        layers=1,
        positions=8,
        vocab=vocab,
        tokenizer_sha256="b" * 64,
    )
    blob = weights(a)
    path = e.cwd.parent / "base.safetensors"
    path.write_bytes(blob)
    path.chmod(0o600)
    meta = {
        "schema_version": 1,
        "project": "demo",
        "version": 1,
        "author": "fixture",
        "ownership": "fixture",
        "origin": "independent_owner",
        "license": "owner-grant",
        "independent": True,
        "consent": True,
        "expires": int(time.time()) + 600,
        "retention": "owner_managed",
        "restrictions": "local_only",
        "confidentiality": "private",
    }
    b = data.Base(
        **meta,
        id="arithmetic",
        source_sha256=reg.sha(blob),
        lineage=[reg.sha(blob)],
        format=data.SCHEMA,
        architecture=a,
        permits_evaluation=True,
        architecture_reviewed=True,
        permits_fine_tuning=True,
    )
    data.import_base(e, b, path)
    ref = data.Ref(id=b.id, version=b.version, digest=b.source_sha256)
    raw = b"\n".join(
        reg.encode({"split": k, "group": str(i), "prompt": [i, 1], "target": [2, 1]})
        for i, k in enumerate(("train", "train", "validation", "test"))
    )
    m = data.Dataset.model_validate(
        meta
        | {
            "id": name,
            "format": "token-pairs-jsonl-v1",
            "source_sha256": reg.sha(raw),
            "lineage": [reg.sha(raw)],
            "base": ref,
            "purposes": ["train", "evaluate"],
            "tokenizer_sha256": a.tokenizer_sha256,
            "privacy_reviewed": True,
            "split_reviewed": True,
        }
        | flags
    )
    d = data.import_data(e, m, raw)
    return ref, d


def request(ref, d):
    return jobs.Start(
        action="start",
        method="lora",
        dataset=d["id"],
        version=1,
        digest=d["digest"],
        adapter=lora.Config(base=ref, rank=2),
        seed=3,
        epochs=2,
        confirmed=True,
        request_id="1" * 32,
    )


@pytest.mark.parametrize(
    "flags",
    [
        {"privacy_reviewed": False},
        {"tokenizer_sha256": "a" * 64},
        {"license": "unknown"},
        {"split_reviewed": False},
        {"independent": False},
    ],
)
def test_quarantine(e, flags):
    _, d = setup(e, **flags)
    assert d["status"] == "QUARANTINED" and not d["rows"]


def test_stream_and_restore(e):
    ref, _ = setup(e, width=32, vocab=40000)
    ns = reg.scope(e, "demo")
    backup = e.cwd.parent / "archive"
    backup.mkdir(mode=0o700)
    assert lab_backup.verify(e, backup) == 2
    assert data.copy_base(reg.path_for(backup, ns, ref.digest), ref.digest) > reg.BOUND
    path = e.cwd.parent / "base.safetensors"
    link = path.with_suffix(".link")
    link.symlink_to(path)
    with pytest.raises(ValueError):
        data.copy_base(link, ref.digest)
    with pytest.raises(ValueError):
        data.copy_base(path, "c" * 64)
    with pytest.raises(ValueError):
        data.copy_base(
            path,
            ref.digest,
            architecture=data.Architecture(
                hidden=4,
                heads=2,
                layers=1,
                positions=8,
                vocab=8,
                tokenizer_sha256="b" * 64,
            ),
        )
    cfg = e.cfg.model_copy(deep=True)
    cfg.workspace_root = str(e.cwd.parent / "restore")
    copy = Engine(cfg, e.cwd)
    e.db.backup(copy.db)
    data.revoke_base(e, "demo", ref)
    lab_backup.restrict_restored(e, copy)
    assert reg.fetch(copy, ns, "base", ref.id, 1)["status"] == "REVOKED"


def test_no_cross_split():
    row = {"split": "train", "group": "1", "prompt": [1], "target": [2] * 12}
    for overrides in ({"prompt": [3], "group": "2"}, {"prompt": [4]}, {"group": "2"}):
        with pytest.raises(ValueError, match="leakage|overlap|duplicate"):
            data.pairs(
                reg.encode(row)
                + b"\n"
                + reg.encode(row | {"split": "test"} | overrides),
                {"positions": 16, "vocab": 8},
            )


def test_seal(e):
    root = e.cwd.parent / "torch"
    pkgs = root / "packages"
    pkgs.mkdir(parents=True, mode=0o700)
    file = pkgs / "arithmetic"
    file.write_bytes(b"1")
    file.chmod(0o600)
    seal = root / "seal.json"
    seal.write_bytes(
        reg.encode(
            {"packages": env.fingerprint(pkgs), "lock": reg.sha(env.LOCK.read_bytes())}
        )
    )
    seal.chmod(0o600)
    with patch.object(env, "RUNTIME", root):
        env.verify()
        file.write_bytes(b"2")
        with pytest.raises(ValueError, match="runtime changed"):
            env.verify()


@host
def test_bound(e):
    ref, d = setup(e)
    req = request(ref, d)
    with patch.object(env, "stamp", return_value="d" * 64):
        for wrong in (
            None,
            lora.Config(base=ref, rank=9),
            lora.Config(base=ref, last_layers=2),
            lora.Config(base=ref.model_copy(update={"digest": "c" * 64})),
        ):
            with pytest.raises(ValueError):
                jobs.launch(e, "demo", req.model_copy(update={"adapter": wrong}))
        i = jobs.launch(e, "demo", req)
        assert i == jobs.launch(e, "demo", req)
        change(e, i, "pause")
        data.revoke_base(e, "demo", ref)
        with pytest.raises(ValueError):
            change(e, i, "resume")
        assert jobs.get(e, i)["status"] == "PAUSED"
        assert not lab_api.view(e, "demo")["datasets"][0]["lora_ready"]


@host
@pytest.mark.skipif(
    not os.environ.get("LAB_TEST_RUNTIME"), reason="requires sealed CPU wheels"
)
def test_cpu(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(exercise(e))


async def exercise(e):
    e.cfg.task_timeout = 120
    ref, d = setup(e)
    req = request(ref, d)
    assert lab_api.view(e, "demo")["datasets"][0]["lora_ready"]
    i = jobs.launch(e, "demo", req)
    epoch = jobs.epoch

    async def pause(*args):
        # The epoch has run, and its checkpoint has not yet been published.
        result = await epoch(*args)
        change(e, i, "pause")
        return result

    with patch.object(jobs, "epoch", side_effect=pause):
        await e.schedule(i)
    t = jobs.get(e, i)
    assert (t["status"], t["epoch"]) == ("PAUSED", 1), t["reason"]
    other = Engine(e.cfg, e.cwd)
    change(other, i, "resume")
    await other.schedule(i)
    t = jobs.get(other, i)
    assert t["status"] == "COMPLETED" and t["epoch"] == 2, t["reason"]
    assert t["metrics"]["baseline_loss"] > 0 and t["metrics"]["loss"] > 0
    model = reg.fetch(other, t["scope"], "model", i, 1)
    assert model["parameters"] == 32 and model["deployment"] == "OFFLINE"
    obj = json.loads(reg.read(other.root, t["scope"], model["digest"]))
    vec = struct.unpack("<32f", base64.b64decode(obj["weights"]))
    assert any(vec[8:16]) and any(vec[24:])
    with pytest.raises(ValueError, match="offline"):
        lab_release.eligible(other, "demo", model, serving=False)
    with pytest.raises(ValueError, match="offline"):
        lab_release.challenge(t["scope"], model)
    view = lab_api.view(other, "demo")
    assert view["models"][0]["block_reason"] == "offline_adapter" and obj[
        "weights"
    ] not in str(view)
    j = jobs.launch(other, "demo", req.model_copy(update={"request_id": "2" * 32}))
    await other.schedule(j)
    u = jobs.get(other, j)
    assert u["status"] == "COMPLETED" and u["metrics"] == t["metrics"]
    assert reg.fetch(other, t["scope"], "model", j, 1)["digest"] == model["digest"]
    assert not other.db.execute("SELECT 1 FROM lab_leases").fetchone()
    assert not other.db.execute("SELECT 1 FROM units").fetchone()
    print(
        "Fixed CPU fixture",
        [(h["ram_mb"], h["seconds"]) for h in t["history"] + u["history"]],
    )


def test_large_orphan(e):
    from worker import lab_artifacts

    ref, _ = setup(e)
    ns = reg.scope(e, "demo")
    blob = b"0" * (reg.BOUND + 1)
    path = reg.path_for(e.root, ns, reg.sha(blob))
    path.write_bytes(blob)
    path.chmod(0o600)
    os.utime(path, (1, 1))
    with pytest.raises(ValueError, match="version conflict"):
        setup(e, width=32, vocab=40000)
    assert not reg.path_for(
        e.root, ns, reg.sha((e.cwd.parent / "base.safetensors").read_bytes())
    ).exists()
    planned = lab_artifacts.collect(e, "demo")
    assert planned["count"] == 1
    assert lab_artifacts.collect(e, "demo", planned["plan"])["applied"]
    assert not path.exists()
    assert reg.path_for(e.root, ns, ref.digest).exists()


@host
@pytest.mark.parametrize(
    ("op", "state"),
    [
        ("cancel", "CANCELLED"),
        ("pause", "PAUSED"),
        ("revoke", "FAILED"),
        ("limits", "FAILED"),
    ],
)
def test_interrupt_during_prepare(e, op, state):
    ref, d = setup(e)

    async def interrupt(*args):
        if op == "limits":
            e.cfg.resource_limits.memory_mb = 512
        elif op == "revoke":
            data.revoke_base(e, "demo", ref)
        else:
            change(e, i, op)

    with (
        patch.object(env, "stamp", return_value="d" * 64),
        patch.object(lora, "prepare", side_effect=interrupt) as prep,
        patch.object(jobs, "epoch", side_effect=AssertionError) as epoch,
    ):
        i = jobs.launch(e, "demo", request(ref, d))
        asyncio.run(e.schedule(i))
    prep.assert_awaited_once()
    epoch.assert_not_called()
    assert jobs.get(e, i)["status"] == state


def test_duplicate_short_sequence_shifted_boundary():
    rows = [
        {"split": "train", "group": "1", "prompt": [1, 2], "target": [3, 4]},
        {"split": "test", "group": "2", "prompt": [1, 2, 3], "target": [4]},
    ]
    with pytest.raises(ValueError, match="duplicate sequence"):
        data.pairs(b"\n".join(map(reg.encode, rows)), {"positions": 8, "vocab": 8})

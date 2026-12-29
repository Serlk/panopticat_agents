"""Deterministic arithmetic tests of isolated gradients, no language or reusable data."""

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

from worker import lab_api, lab_release
from worker import lab_jobs as jobs
from worker import lab_lora as lora
from worker import lab_lora_data as data
from worker import lab_lora_env as env
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_jobs import change
from .test_lab_lora import request, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


def arithmetic():
    # Fixed integer order; reverse only to test gradient sign at the origin.
    return [
        {
            "split": split,
            "group": str(i),
            "prompt": [i, 1],
            "chosen": [i, 2],
            "rejected": [i, 3, 1],
        }
        for i, split in enumerate(("train", "train", "validation", "test"))
    ]


def preference_fixture(e, source, *, reverse=False, **flags):
    rows = arithmetic()
    if reverse:
        for row in rows:
            row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
    raw = b"\n".join(map(reg.encode, rows))
    props = {k: source[k] for k in data.DatasetSource.model_fields}
    meta = data.PreferenceDataset.model_validate(
        props
        | {
            "id": "z-reverse" if reverse else "z-preferences",
            "format": "token-preferences-jsonl-v1",
            "preference_source": "independent_human",
            "permits_preference_training": True,
            "source_sha256": reg.sha(raw),
            "lineage": [reg.sha(raw)],
        }
        | flags
    )
    return data.import_data(e, meta, raw)


def dpo_request(ref, d):
    req = request(ref, d).model_dump()
    req["method"] = "dpo"
    req["adapter"]["beta"] = 0.2
    return jobs.Start.model_validate(req)


@pytest.mark.parametrize(
    "changes",
    [
        {"chosen": [2, 3, 1]},  # identical alternatives
        {"rejected": [0, 8]},  # outside vocabulary
        {"rejected": [1] * 7},
        {"chosen": [True]},
        {"prompt": [0, 1, 0], "chosen": [3, 1]},  # shifted boundary, rejected -> chosen
        {"group": "0"},
        {"label": 1},
    ],
)
def test_preference_checks_both_branches(changes):
    rows = arithmetic()
    rows[2].update(changes)
    with pytest.raises(ValueError):
        data.pairs(
            b"\n".join(map(reg.encode, rows)),
            {"positions": 8, "vocab": 8},
            preference=True,
        )


def test_span_and_volume():
    rows = arithmetic()
    arch = {"positions": 24, "vocab": 8}
    raw = b"\n".join(map(reg.encode, rows))
    with (
        patch.object(data, "MAX_TOKENS", 35),
        pytest.raises(ValueError, match="token limit"),
    ):
        data.pairs(raw, arch, preference=True)
    with patch.object(data, "MAX_TOKENS", 36):
        assert len(data.pairs(raw, arch, preference=True)) == 4
    rows[0]["rejected"] = [1] * 12
    rows[3]["chosen"] = [1] * 12
    with pytest.raises(ValueError, match="overlap"):
        data.pairs(b"\n".join(map(reg.encode, rows)), arch, preference=True)


@pytest.mark.parametrize(
    "flags",
    [
        {"permits_preference_training": False},
        {"privacy_reviewed": False},
        {"independent": False},
        {"author": "codex"},
        {"license": "unknown"},
    ],
)
def test_no_implicit_preference_grant(e, flags):
    _, source = setup(e)
    d = preference_fixture(e, source, **flags)
    assert d["status"] == "QUARANTINED" and not d["rows"]
    assert not reg.permissions(d)["train"]


@host
def test_binding_and_revocation(e):
    ref, source = setup(e)
    with pytest.raises(ValidationError):
        preference_fixture(e, source, preference_source="model")
    d = preference_fixture(e, source)
    assert d["method"] == "dpo" and d["status"] == "READY"
    req = dpo_request(ref, d)
    for beta in (0, -1, True, "0.1", math.nan, math.inf, 1.1):
        with pytest.raises(ValidationError):
            lora.Config(base=ref, beta=beta)
    with patch.object(env, "stamp", return_value="d" * 64):
        for bad in (
            request(ref, d),
            dpo_request(ref, source),
            req.model_copy(update={"adapter": lora.Config(base=ref)}),
            req.model_copy(update={"confirmed": False}),
            request(ref, source).model_copy(update={"adapter": req.adapter}),
        ):
            with pytest.raises(ValueError):
                jobs.launch(e, "demo", bad)
        i = jobs.launch(e, "demo", req)
        assert i == jobs.launch(e, "demo", req)
        with pytest.raises(ValueError, match="request conflict"):
            jobs.launch(
                e,
                "demo",
                req.model_copy(update={"adapter": lora.Config(base=ref, beta=0.25)}),
            )
        t = jobs.get(e, i)
        t["adapter"]["beta"] = 0.3
        with pytest.raises(ValueError, match="inputs changed"):
            lora.check(e, t)
        change(e, i, "pause")
        reg.revoke(e, "demo", d["id"], 1, d["digest"])
        with pytest.raises(ValueError):
            change(e, i, "resume")
        assert jobs.get(e, i)["status"] == "PAUSED"


def vector(e, t):
    cp = json.loads(reg.read(e.root, t["scope"], t["checkpoint"]))
    return struct.unpack("<32f", base64.b64decode(cp["state"]["weights"]))


@host
@pytest.mark.skipif(
    not os.environ.get("LAB_TEST_RUNTIME"), reason="requires sealed CPU wheels"
)
def test_cpu_preference(e):
    with patch.object(env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(exercise(e))


async def exercise(e):
    e.cfg.task_timeout = 120
    ref, source = setup(e)
    d = preference_fixture(e, source)
    req = dpo_request(ref, d)
    i = jobs.launch(e, "demo", req)
    epoch = jobs.epoch

    async def pause(*args):
        # The epoch has run, and its checkpoint has not yet been published.
        result = await epoch(*args)
        change(e, i, "pause")
        return result

    with patch.object(jobs, "epoch", side_effect=pause):
        await e.schedule(i)
    first = jobs.get(e, i)
    assert (first["status"], first["epoch"]) == ("PAUSED", 1), first["reason"]
    assert first["history"][0]["target_tokens"] == 10
    assert first["history"][0]["loss"] < math.log(2)
    other = Engine(e.cfg, e.cwd)
    change(other, i, "resume")
    await other.schedule(i)
    t = jobs.get(other, i)
    assert (t["status"], t["epoch"]) == ("COMPLETED", 2), t["reason"]
    assert t["metrics"]["baseline_loss"] == pytest.approx(math.log(2))
    assert t["metrics"]["baseline_relative_ties"] == 1
    prev = json.loads(reg.read(other.root, t["scope"], first["checkpoint"]))["state"]
    final = json.loads(reg.read(other.root, t["scope"], t["checkpoint"]))["state"]
    lora.validate(final, first, prev)
    for forged in (
        {"baseline_loss": 0.0},
        {"loss": math.nan},
        {"relative_wins": 1.0, "relative_ties": 1.0},
        {"baseline_relative_ties": 0.0},
        {"pair_accuracy": -0.1},
    ):
        with pytest.raises(ValueError):
            lora.validate(final | {"metrics": final["metrics"] | forged}, first, prev)
    model = reg.fetch(other, t["scope"], "model", i, 1)
    assert model["architecture"] == "dpo" and model["deployment"] == "OFFLINE"
    with pytest.raises(ValueError, match="offline"):
        lab_release.eligible(other, "demo", model, serving=False)
    assert lab_api.view(other, "demo")["models"][0]["block_reason"] == "offline_adapter"
    j = jobs.launch(other, "demo", req.model_copy(update={"request_id": "2" * 32}))
    await other.schedule(j)
    u = jobs.get(other, j)
    assert t["metrics"] == u["metrics"] and vector(other, t) == vector(other, u)
    assert reg.fetch(other, t["scope"], "model", j, 1)["digest"] == model["digest"]
    reverse = dpo_request(ref, preference_fixture(other, source, reverse=True))
    z = jobs.launch(
        other, "demo", reverse.model_copy(update={"request_id": "3" * 32, "epochs": 1})
    )
    await other.schedule(z)
    opposite = jobs.get(other, z)
    assert opposite["status"] == "COMPLETED"
    a, b = vector(other, first), vector(other, opposite)
    for offset in (8, 24):
        assert any(a[offset : offset + 8])
        assert a[offset : offset + 8] == pytest.approx(
            [-x for x in b[offset : offset + 8]], abs=1e-10
        )
    assert opposite["history"][0]["loss"] < math.log(2)
    assert not other.db.execute("SELECT 1 FROM lab_leases").fetchone()
    assert not other.db.execute("SELECT 1 FROM units").fetchone()
    print(
        "DPO arithmetic fixture RSS MiB / seconds",
        [
            (h["ram_mb"], h["seconds"])
            for h in t["history"] + u["history"] + opposite["history"]
        ],
    )

"""Numerical parser and permission fixtures only. Never imported to real Lab storage."""

import json
import time

import pytest

from worker import lab_registry as reg
from worker.engine import Engine

from .test_system import e as e  # noqa: PLC0414


def sample():
    return b"\n".join(
        reg.encode({"x": [i], "y": i % 2, "split": k, "group": "fixture" + str(i)})
        for i, k in enumerate(["train", "train", "validation", "test"])
    )


def manifest(raw, **kw):
    d = {
        "schema_version": 1,
        "id": "fixture",
        "version": 1,
        "project": "demo",
        "method": "linear",
        "format": "jsonl",
        "origin": "measurements",
        "author": "fixture",
        "ownership": "fixture",
        "license": "owner-grant",
        "consent": True,
        "independent": True,
        "purposes": ["train", "evaluate"],
        "restrictions": "local_only",
        "confidentiality": "private",
        "source_sha256": reg.sha(raw),
        "lineage": [reg.sha(raw)],
        "expires": int(time.time()) + 3600,
    }
    return reg.Manifest.model_validate(d | kw)


def seed(e, **kw):
    e.register(e.cwd, "demo")
    raw = sample()
    return reg.ingest(e, manifest(raw, **kw), raw)


def test_scope_and_integrity(e):
    data = seed(e)
    assert data["train"] and not data["export"] and data["rows"] == 4
    with pytest.raises(ValueError):
        seed(e)
    ns = reg.scope(e, "demo")
    assert reg.read(e.root, ns, data["digest"])
    other = Engine(e.cfg, e.cwd)
    assert reg.fetch(other, ns, "dataset", "fixture", 1)["digest"] == data["digest"]
    with pytest.raises(ValueError):
        reg.fetch(e, "a" * 64, "dataset", "fixture", 1)
    with pytest.raises(ValueError):
        reg.revoke(e, "demo", "fixture", 1, "0" * 64)
    assert not reg.revoke(e, "demo", "fixture", 1, data["digest"])["train"]
    assert other.db.execute("select count(*) from lab_history").fetchone()[0] == 2
    assert all(
        "fixture" not in s[0]
        for s in e.db.execute("SELECT sanitized_payload FROM events WHERE source='lab'")
    )
    path = reg.path_for(e.root, ns, data["digest"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        reg.read(e.root, ns, data["digest"])
    link = e.root / "unsafe"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        reg.regular(link)


def test_policy(e):
    for i, kw in enumerate(
        [
            {"independent": False},
            {"license": "other"},
            {"consent": False},
            {"author": "OpenAI"},
            {"restrictions": "unknown"},
            {"origin": "unknown"},
            {"expires": 1},
        ]
    ):
        data = seed(e, version=i + 1, **kw)
        assert (
            not data["train"]
            and not data["evaluate"]
            and data["status"] == "QUARANTINED"
        )
    assert not (e.root / "lab-blobs").exists()
    raw = sample()
    with pytest.raises(ValueError):
        reg.ingest(e, manifest(raw), raw + b" ")
    version = seed(e, version=8, purposes=["evaluate"])
    assert version["evaluate"] and not version["train"]


def test_numeric_isolation(e):
    e.register(e.cwd, "demo")
    raw = sample()
    for i, extra in enumerate(
        [
            b'{"x":[1.00000001],"y":1,"split":"test","group":"test"}',
            b'{"x":[99],"y":0,"split":"validation","group":"fixture0"}',
            b'{"x":[NaN],"y":0,"split":"test","group":"g"}',
            b'{"x":[1],"y":0,"y":1,"split":"test","group":"g"}',
            b'{"password":"fake-only"}',
        ]
    ):
        invalid = raw + b"\n" + extra
        assert (
            reg.ingest(e, manifest(invalid, version=i + 1), invalid)["status"]
            == "QUARANTINED"
        )
    assert len(reg.rows(raw + b"\n" + raw, "jsonl", "linear")) == 4
    assert len(reg.rows(b"split,group,x,y\ntrain,a,[1],0", "csv", "linear")) == 1
    assert "fixture1" not in json.dumps(reg.rows(raw, "jsonl", "linear"))

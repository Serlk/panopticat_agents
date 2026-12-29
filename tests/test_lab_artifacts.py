import os
import time

import pytest

from worker import lab_artifacts as artifacts
from worker import lab_registry as reg

from .test_lab_registry import seed
from .test_system import e as e  # noqa: PLC0414


def test_private_history_and_offline_gc(e):
    before = time.time()
    data = seed(e)
    ns = reg.scope(e, "demo")
    assert not artifacts.timeline(e, "demo", before, 10)
    latest = artifacts.timeline(e, "demo", time.time(), 10)[0]
    assert latest["digest"] == data["digest"] and latest["event"] == "LAB_DATASET_READY"
    orphan = reg.put(e.root, ns, b"expired unreferenced checkpoint")
    fresh = reg.put(e.root, ns, b"recent unreferenced checkpoint")
    for d in (orphan, data["digest"]):
        os.utime(reg.path_for(e.root, ns, d), (1, 1))
    with e.lock("orchestrator"), pytest.raises(ValueError):
        artifacts.collect(e, "demo")
    plan = artifacts.collect(e, "demo")
    assert plan["count"] == 1 and not plan["applied"]
    with pytest.raises(ValueError):
        artifacts.collect(e, "demo", "0" * 64)
    e.db.execute("INSERT INTO lab_leases VALUES('local-cpu','test',1,1)")
    with pytest.raises(ValueError):
        artifacts.collect(e, "demo", plan["plan"])
    e.db.execute("DELETE FROM lab_leases")
    assert reg.read(e.root, ns, orphan)
    assert artifacts.collect(e, "demo", plan["plan"])["applied"]
    assert reg.read(e.root, ns, fresh)
    assert reg.read(e.root, ns, data["digest"])
    assert not reg.path_for(e.root, ns, orphan).exists()

from unittest.mock import patch

import pytest

from worker import lab_capacity as capacity
from worker import lab_jobs as lab
from worker.engine import Engine

from .test_lab_jobs import change, queued
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@host
@run
async def test_offline_reservation(e):
    i, _ = queued(e)
    with pytest.raises(ValueError):
        capacity.configure(e, "UNSAFE", False)
    capacity.configure(e, "GAMING", False)
    assert not lab.pending(e)
    await e.schedule(i)
    assert lab.get(e, i)["status"] == "WAITING_FOR_RESOURCES"
    other = Engine(e.cfg, e.cwd)
    assert capacity.blocked(other) == "reserved"
    capacity.configure(other, "AI_TRAINING", False)
    original = lab.epoch

    async def drain(*args):
        # The epoch has run, and its checkpoint has not yet been published.
        result = await original(*args)
        capacity.configure(other, "AI_TRAINING", True)
        return result

    with patch.object(lab, "epoch", side_effect=drain):
        await e.schedule(i)
    job = lab.get(e, i)
    assert (
        job["status"] == "PAUSED" and job["checkpoint"] and job["reason"] == "draining"
    )
    assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()
    capacity.configure(other, "DEVELOPMENT", False)
    other.db.close()
    assert not lab.pending(e)
    change(e, i, "resume")
    await e.schedule(i)
    assert lab.get(e, i)["status"] == "COMPLETED"

"""Cross-process CPU admission with simulated Linux data and a disposable registry."""

import asyncio
import time

import pytest

from worker import codex_pressure as pressure
from worker import lab_workloads
from worker.codex_memory import Monitor
from worker.codex_proc import Collector
from worker.store import Store

from .lab_inference_pilot import signed_fixture
from .test_codex_proc import linux as linux  # noqa: PLC0414
from .test_lab_paired import another, cli
from .test_profiles import put
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


@host
def test_guarded_cli(e, linux):
    asyncio.run(guarded(e, linux))


async def guarded(e, linux):
    home = e.root.parent
    _, a = await signed_fixture(e, home)
    req = await another(e, a["id"])
    put(e, text='ram_class="high"')
    e.codex_memory = m = Monitor(e, Collector(*linux))
    assert not pressure.external_reason(e, "demo")
    m.change(e, pressure.Settings(guard=True))
    (linux[0] / "meminfo").write_text(
        "MemAvailable: 4000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"
    )
    now = time.monotonic()
    for delta in [60, 30, 0]:
        await m.poll(e, mono=now - delta)
    assert pressure.applied(e) == 1
    assert pressure.external_reason(e, "demo") == "heavy"
    assert cli(home, req).returncode == 2
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
    assert not e.db.execute(
        "SELECT 1 FROM lab_objects WHERE kind='paired_benchmark'"
    ).fetchone()
    m.change(e, pressure.Settings(guard=False))
    assert cli(home, req).returncode == 0
    m.change(e, pressure.Settings(guard=True))
    assert pressure.external_reason(e, "demo") == "heavy"
    e.db.execute("UPDATE cm_admission SET measured=measured-61")
    assert not pressure.external_reason(e, "demo")
    m.change(e, pressure.Settings(enabled=False))
    assert not e.db.execute("SELECT 1 FROM cm_admission").fetchone()


def test_severe_external_and_restart(e, linux):
    put(e)
    e.codex_memory = m = Monitor(e, Collector(*linux))
    m.pressure.last = time.monotonic()
    m.pressure.level = 2
    m.change(e, pressure.Settings(guard=True))
    writer = Store(e.cfg, existing=True)
    try:
        assert not pressure.external_reason(writer, "demo")
        e.db.execute("INSERT INTO units(unit,task) VALUES(?,?)", ("busy", "reserved"))
        assert pressure.external_reason(writer, "demo") == "one_at_a_time"
        with (
            pytest.raises(lab_workloads.Busy),
            lab_workloads.worker(
                writer, "slot-0", "test", "INFERENCE", external_project="demo"
            ),
        ):
            pytest.fail()
        assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
        Monitor(e, Collector(*linux))
        assert not pressure.external_reason(writer, "demo")
    finally:
        writer.db.close()


def test_settings_atomic_on_write_error(e, linux):
    from unittest.mock import patch

    m = Monitor(e, Collector(*linux))
    with (
        patch.object(pressure, "publish", side_effect=ValueError("test")),
        pytest.raises(ValueError),
    ):
        m.change(e, pressure.Settings(guard=True))
    assert not m.settings.guard
    assert not e.db.execute("SELECT 1 FROM cm_config").fetchone()

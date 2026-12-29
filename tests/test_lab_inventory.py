"""Private temporary stores, static transport fixtures. Never contact an external node."""

import asyncio
import time
from unittest.mock import patch

import pytest

from worker import lab_api, lab_backup, lab_preflight
from worker import lab_inventory as inv
from worker import lab_node_probe as probe
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_preflight import spec as spec  # noqa: PLC0414
from .test_system import e as e  # noqa: PLC0414

NODE = "compute-01"
PEER = "operator@192.168.10.11"


def inventory():
    return {
        "os": "arch",
        "release": None,
        "kernel": "6.9.4",
        "kernel_build": "0" * 64,
        "python": "3.14.2",
        "cpu": 4,
        "ram_mib": 1024,
        "free_mib": 512,
        "disk_mib": 2,
        "gpus": [
            {
                "pci": "0x747e",
                "gfx": "gfx1101",
                "driver": "amdgpu",
                "vram_mib": 1000,
                "used_mib": 999,
                "busy_pct": 0,
                "render_access": True,
            }
        ],
        "kfd_access": True,
        "rocm": None,
        "hip": None,
        "backend": "CPU",
        "packages": dict.fromkeys(probe.PACKAGES) | {"torch": "2.10.0"},
    }


def keep(e, node=NODE, **changes):
    ticket = inv.begin(e, node, PEER)
    inv.finish(
        e,
        node,
        ticket,
        (
            inv.Inventory.model_validate(inventory() | changes),
            reg.sha(inv.SCRIPT.read_bytes()),
        ),
    )
    return inv.snapshot(e, node)


def test_save(e):
    e.register(e.cwd, "demo")
    a = keep(e)
    assert (
        a["status"] == "OBSERVED" and not a["training"] and "TORCH_CPU" in a["blockers"]
    )
    b = keep(e, free_mib=1)
    assert b["fingerprint"] == a["fingerprint"]
    c = keep(e, kernel="6.9.5")
    assert c["fingerprint"] != a["fingerprint"]
    copy = Engine(e.cfg, e.cwd)
    with patch.object(inv, "observe", side_effect=AssertionError):
        assert lab_api.view(copy, "demo")["inventory"] == [c]
    events = copy.db.execute(
        "SELECT agent_id,project_id,task_id,sanitized_payload FROM events WHERE event_type='LAB_NODE_PROBE_COMPLETED'"
    ).fetchall()
    assert len(events) == 3 and all(tuple(r)[:3] == (NODE, None, None) for r in events)
    assert PEER not in str(
        [tuple(row) for row in copy.db.execute("SELECT * FROM lab_inventory")]
    )
    assert PEER not in str(c)
    with pytest.raises(ValueError, match="different endpoint"):
        inv.begin(copy, NODE, "operator@192.168.10.12")
    assert inv.snapshot(copy, NODE) == c


def test_late_and_interrupted(e):
    old = inv.begin(e, NODE, PEER)
    newer = inv.begin(e, NODE, PEER)
    inv.finish(e, NODE, newer, None)
    with pytest.raises(ValueError, match="superseded"):
        inv.finish(
            e,
            NODE,
            old,
            (
                inv.Inventory.model_validate(inventory()),
                reg.sha(inv.SCRIPT.read_bytes()),
            ),
        )
    with pytest.raises(ValueError):
        inv.finish(e, NODE, newer, None)
    assert inv.snapshot(e, NODE)["status"] == "UNAVAILABLE"
    inv.begin(e, NODE, PEER)
    assert inv.snapshot(e, NODE)["status"] == "CHECKING"
    with patch.object(inv.time, "time", return_value=time.time() + 16):
        assert inv.snapshot(e, NODE)["status"] == "STALE"


def test_invalidated(e):
    a = keep(e)
    for when in (a["observed_at"] - 100, a["observed_at"] + inv.TTL):
        with patch.object(inv.time, "time", return_value=when):
            r = inv.snapshot(e, NODE)
            assert r["status"] == "STALE" and "inventory" not in r and not r["training"]
    e.db.execute("UPDATE lab_inventory SET script='changed'")
    assert inv.snapshot(e, NODE)["status"] == "INVALID"
    keep(e)
    e.db.execute("UPDATE lab_inventory SET body='not json'")
    assert inv.snapshot(e, NODE)["status"] == "INVALID"
    keep(e)
    cfg = e.cfg.model_copy(deep=True)
    cfg.workspace_root = str(e.cwd.parent / "copy")
    copy = Engine(cfg, e.cwd)
    e.db.backup(copy.db)
    lab_backup.restrict_restored(e, copy)
    assert inv.snapshot(copy, NODE)["status"] == "STALE"


def test_offline(e):
    keep(e)
    with (
        patch.object(inv, "observe", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        asyncio.run(inv.refresh(e, NODE, PEER))
    assert inv.snapshot(e, NODE)["status"] == "UNAVAILABLE"


@pytest.mark.parametrize(
    "change",
    [
        {"os": "<svg>"},
        {"cpu": True},
        {"backend": "HIP"},
        {"ram_mib": 12},
        {"extra": "unknown"},
        {"packages": {"torch": "3.5.0"}},
        {"gpus": [inventory()["gpus"][0] | {"used_mib": 1001}]},
        {"rocm": "file:///tmp/x"},
    ],
)
def test_bad_input(change):
    with pytest.raises(ValueError):
        inv.parse(
            reg.encode({"v": 1, "nonce": "ok", "inventory": inventory() | change}), "ok"
        )


def test_envelope():
    for raw in (
        b'{"v":1,"v":1}',
        b"x" * (inv.CAP + 1),
        reg.encode({"v": 1, "nonce": "old", "inventory": inventory()}),
        reg.encode({"v": True, "nonce": "ok", "inventory": inventory()}),
    ):
        with pytest.raises(ValueError):
            inv.parse(raw, "ok")


@pytest.mark.parametrize(
    ("target", "key"),
    [
        ("example", None),
        ("me@8.8.8.8", None),
        ("me@192.168.0.2;echo", None),
        ("-o@192.168.2.2", None),
        (PEER, "../config"),
        (PEER, "a/b"),
        (None, "test"),
    ],
)
def test_bounded_cli(target, key):
    with pytest.raises(ValueError):
        inv.command(target, key, "0" * 32)


def test_ssh_is_fixed():
    nonce = "1" * 32
    cmd = inv.command(PEER, "id_test", nonce)
    assert "IdentityAgent=none" in cmd and "StrictHostKeyChecking=yes" in cmd
    assert cmd[-7:] == [PEER, "/usr/bin/python3", "-I", "-S", "-B", "-", nonce]


def test_no_execution(e, spec):
    current = keep(e, rocm="7.0", hip="7.0", backend="HIP")
    plan = lab_preflight.Plan.model_validate(spec)
    result = lab_preflight.inspect_node(
        e, NODE, plan, attested=True, expected_fingerprint="0" * 64
    )
    assert current["fingerprint"] == result["node"]["fingerprint"]
    assert result["status"] == "BLOCKED" and not result["execution_authorized"]
    assert {
        "NO_GPU_TEST",
        "NO_EXCLUSIVE_LEASE",
        "environment_changed",
        "observed_vram_insufficient_or_unknown",
        "observed_ram_insufficient_or_unknown",
        "observed_disk_insufficient_or_unknown",
    } <= set(result["blockers"])
    assert result["observed_mib"]["vram"] == 1


def test_sysfs_and_packages(tmp_path):
    topo = tmp_path / "class/kfd/kfd/topology/nodes/1"
    topo.mkdir(parents=True)
    dev = tmp_path / "class/drm/card1/device"
    (dev / "drm/renderD128").mkdir(parents=True)
    (dev / "vendor").write_text("0x1002")
    (topo / "properties").write_text(
        "gfx_target_version 110001\ndrm_render_minor 128\n"
    )
    assert probe.cards(tmp_path)[0]["gfx"] == "gfx1101"
    marker = tmp_path / "must-not-run"
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch-2.10.0.dist-info").mkdir()
    (tmp_path / "torch/version.py").write_text(
        f"open({str(marker)!r},'w')\n__version__='2.10.0'\nhip=None\ncuda=None"
    )
    libs, backend, hip = probe.libraries(tmp_path)
    assert (
        not marker.exists()
        and backend == "CPU"
        and libs["torch"] == "2.10.0"
        and hip is None
    )


def test_local_runtime(e):
    # No ML import, network, datasets or persistent operator settings.
    result = asyncio.run(inv.refresh(e, NODE))
    assert result["mode"] == "LOCAL" and not result["training"]
    assert "NO_GPU_TEST" in result["blockers"]


def test_overflow():
    argv = [
        "/usr/bin/python3",
        "-ISB",
        "-c",
        "import sys,time;sys.stdin.buffer.read();sys.stdout.buffer.write(b'x'*131072);time.sleep(30)",
    ]
    with (
        patch.object(inv, "command", return_value=argv),
        pytest.raises(ValueError, match="output limit"),
    ):
        asyncio.run(asyncio.wait_for(inv.observe(), 4))


@pytest.mark.parametrize("column", ["mode", "observed", "status", "body"])
def test_corrupt_field(e, column):
    keep(e)
    e.db.execute("UPDATE lab_inventory SET " + column + "=?", ("untrusted",))
    result = inv.listing(e)
    assert result[0]["status"] == "INVALID" and "untrusted" not in str(result)


@pytest.mark.parametrize(
    "v", ["hip='7.0'\ncuda='9.0'", "hip='7.0'\nhip=None\ncuda=None", "hip='7.0'"]
)
def test_ambiguous_runtime(tmp_path, v):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/version.py").write_text("__version__='2.0.0'\n" + v)
    assert probe.libraries(tmp_path)[1:] == ("UNKNOWN", None)

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from worker.codex_proc import Collector

BOOT = "df97e99d-5054-4d55-89c4-5ce092727181"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def write_stat(path, pid, name, parent, start, tty=0, state="S"):
    fields = [state, parent, 0, 0, tty] + [0] * 14 + [start, 0]
    write(path / "stat", f"{pid} ({name}) " + " ".join(map(str, fields)) + "\n")


def process(
    proc, pid, name, parent=1, start=None, *, exe=None, pss=0, tty=0, state="S"
):
    path = proc / str(pid)
    write_stat(
        path, pid, name, parent, start if start is not None else pid * 10, tty, state
    )
    (path / "exe").symlink_to(f"/synthetic/{exe or name}")
    if pss is not None:
        write(
            path / "smaps_rollup",
            f"Pss: {pss} kB\n"
            f"Pss_Anon: {pss // 2} kB\nPss_File: {pss - pss // 2} kB\n"
            "SwapPss: 0 kB\nPrivate_Dirty: 0 kB\n",
        )
    return path


@pytest.fixture
def linux(tmp_path):
    proc, sys = tmp_path / "proc", tmp_path / "sys"
    write(proc / "sys/kernel/random/boot_id", BOOT + "\n")
    write(proc / "uptime", "500.00 0.00\n")
    write(
        proc / "meminfo",
        "MemAvailable: 6000000 kB\nSwapTotal: 32000000 kB\nSwapFree: 30000000 kB\n",
    )
    write(
        proc / "pressure/memory",
        "some avg10=1.23 avg60=4.56 total=33\nfull avg10=0.25 avg60=0.5 total=7\n",
    )
    return proc, sys


def test_nearest_root_and_exact_metrics(linux):
    proc, sys = linux
    codex = process(
        proc, 10, "c) odex", exe="codex", pss=1024**2, tty=os.makedev(136, 7)
    )
    write(codex / "cgroup", "0::/private.slice/panopticat-project.service\n")
    process(proc, 11, "qemu) system", 10, exe="qemu", pss=3 * 1024**2)
    for pid in range(12, 16):
        process(proc, pid, "python", 11, pss=512 * 1024)
    process(proc, 20, "codex", 11, pss=100)
    process(proc, 21, "python", 20, pss=20)
    process(proc, 22, "codex", exe="fake-codex", pss=None)
    process(proc, 23, "codex-helper", exe="codex", pss=None)
    process(proc, 24, "python", 10, pss=None, state="Z")
    sample = Collector(proc, sys).sample()
    root, nested = sample["rows"]
    assert root["pid"] == 10
    assert root["client"]["pss"] == 1024**2
    assert root["children"]["pss"] == 5 * 1024**2
    assert root["tree"]["pss"] == 6 * 1024**2
    assert root["top"][0] == {"pid": 11, "name": "qemu) system", "pss": 3 * 1024**2}
    assert root["tty"] == "pts/7"
    assert root["uptime"] == 500 - 100 / os.sysconf("SC_CLK_TCK")
    assert root["unit"] == "panopticat-project.service"
    assert root["working"] and nested["working"]
    assert nested["tree"]["pss"] == 120
    assert not sample["partial"]
    collector = Collector(proc, sys)
    assert collector.ancestor(21) == nested["id"]
    assert collector.ancestor(11) == root["id"]
    assert collector.ancestor(22) is None


def test_nested_root_counts_as_work_for_outer_root(linux):
    proc, sys = linux
    process(proc, 10, "codex", pss=1)
    process(proc, 11, "codex", 10, pss=2)
    root, nested = Collector(proc, sys).sample()["rows"]
    assert root["children"]["pss"] == 0
    assert root["working"]
    assert not nested["working"]


def test_missing_fields_and_permission_preserve_available_metrics(linux, monkeypatch):
    proc, sys = linux
    process(proc, 10, "codex", pss=10)
    denied = process(proc, 11, "python", 10, pss=5) / "smaps_rollup"
    process(proc, 12, "codex", pss=100)
    child = process(proc, 13, "python", 12, pss=5)
    write(child / "smaps_rollup", "Pss: 5 kB\nSwapPss: 7 kB\n")
    (proc / "pressure/memory").unlink()
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if path == denied:
            raise PermissionError(path)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    sample = Collector(proc, sys).sample()
    denied_row, partial_row = sample["rows"]
    assert sample["partial"] is True
    assert sample["system"]["psi_some"] is None
    assert denied_row["error"] == "smaps_permission_denied"
    assert denied_row["client"]["pss"] == 10
    assert denied_row["children"]["pss"] is None
    assert denied_row["tree"]["pss"] is None
    assert denied_row["working"]
    assert partial_row["error"] == "smaps_incomplete"
    assert partial_row["children"] == {
        "pss": 5,
        "anon": None,
        "file": None,
        "swap": 7,
        "dirty": None,
    }
    assert partial_row["tree"]["pss"] == 105
    assert partial_row["tree"]["swap"] == 7


def test_reused_intermediate_pid_invalidates_descendants(linux, monkeypatch):
    proc, sys = linux
    root = process(proc, 10, "codex", pss=100)
    parent = process(proc, 11, "python", 10, pss=200)
    process(proc, 12, "qemu", 11, pss=300)
    other = process(proc, 20, "codex", pss=400)
    collector = Collector(proc, sys)
    original_memory = collector._memory

    def memory(process_record):
        result = original_memory(process_record)
        if process_record.pid == 12:
            write_stat(parent, 11, "python", 20, 900)
        return result

    monkeypatch.setattr(collector, "_memory", memory)
    sample = collector.sample()
    affected, unaffected = sample["rows"]
    assert affected["working"]
    assert affected["client"]["pss"] == 100
    assert affected["children"]["pss"] is None
    assert affected["top"] == []
    assert affected["error"] == "ancestry_changed"
    assert unaffected["tree"]["pss"] == 400
    assert sample["partial"]
    assert collector.ancestor(12) is None
    write_stat(root, 10, "codex", 1, 150)
    write_stat(other, 20, "codex", 1, 200)
    after_reuse, remaining = collector.sample()["rows"]
    assert after_reuse["id"] != affected["id"]
    assert remaining["id"] == unaffected["id"]
    assert remaining["children"]["pss"] == 200
    write(proc / "sys/kernel/random/boot_id", "0e143355-7936-4572-9dc1-5188cb6a8859\n")
    assert collector.ancestor(10) != after_reuse["id"]


def test_unowned_orphan_and_vanishing_process(linux, monkeypatch):
    proc, sys = linux
    process(proc, 10, "codex", pss=100)
    child = process(proc, 11, "python", 10, pss=200)
    process(proc, 12, "qemu", 99, pss=600)
    collector = Collector(proc, sys)
    original_memory = collector._memory

    def memory(process_record):
        assert process_record.pid != 12
        result = original_memory(process_record)
        if process_record.pid == 11:
            (child / "stat").unlink()
        return result

    monkeypatch.setattr(collector, "_memory", memory)
    sample = collector.sample()
    assert sample["partial"]
    assert sample["rows"][0]["tree"]["pss"] is None
    assert sample["rows"][0]["top"] == []
    assert collector.ancestor(12) is None


def test_uid_boundary(linux, monkeypatch):
    proc, sys = linux
    process(proc, 10, "codex", pss=100)
    foreign = process(proc, 11, "codex", 10, pss=200)
    process(proc, 12, "python", 11, pss=300)
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == foreign:
            return SimpleNamespace(st_uid=os.getuid() + 1)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    collector = Collector(proc, sys)
    (row,) = collector.sample()["rows"]
    assert row["tree"]["pss"] == 100
    assert collector.ancestor(11) is None
    assert collector.ancestor(12) is None


def test_root_pid_reuse_during_rollup(linux, monkeypatch):
    proc, sys = linux
    root = process(proc, 10, "codex", pss=100)
    collector = Collector(proc, sys)
    old_id = collector.ancestor(10)
    original_memory = collector._memory

    def memory(process_record):
        result = original_memory(process_record)
        write_stat(root, 10, "codex", 1, 150)
        return result

    monkeypatch.setattr(collector, "_memory", memory)
    sample = collector.sample()
    assert sample["rows"] == []
    assert sample["partial"]
    assert collector.ancestor(10) != old_id


def test_system_psi_zram_and_scoped_oom_delta(linux):
    proc, sys = linux
    for index, size, used in ((0, 4, 1024), (1, 28, 2048)):
        write(sys / f"block/zram{index}/disksize", str(size * 1024**3))
        write(sys / f"block/zram{index}/mm_stat", f"9000 1200 {used} 30000 0 0 0 0 0\n")
    write(proc / "self/cgroup", "0::/private.slice/panopticat.service\n")
    events = sys / "fs/cgroup/private.slice/panopticat.service/memory.events"
    write(events, "oom 7\noom_kill 4\n")
    collector = Collector(proc, sys)
    assert collector.sample()["system"] == {
        "available": 6000000,
        "swap_total": 32000000,
        "swap_free": 30000000,
        "psi_some": 1.23,
        "psi_full": 0.25,
        "zram_capacity": 32 * 1024**2,
        "zram_used": 3,
        "oom_delta": None,
        "oom_scope": "panopticat.service",
    }
    write(events, "oom 11\noom_kill 6\n")
    assert collector.sample()["system"]["oom_delta"] == 2
    assert collector.sample()["system"]["oom_delta"] == 0
    write(events, "oom 1\noom_kill 1\n")
    assert collector.sample()["system"]["oom_delta"] is None
    (sys / "block/zram0/mm_stat").unlink()
    sample = collector.sample()
    assert sample["partial"]
    assert sample["system"]["zram_capacity"] == 32 * 1024**2
    assert sample["system"]["zram_used"] is None


def test_limits_reads_to_approved_proc_files_and_top_ten(linux, monkeypatch):
    proc, sys = linux
    process(proc, 10, "codex", pss=10)
    for pid in range(11, 23):
        process(proc, pid, "python", 10, pss=pid)
    process(proc, 23, "python", pss=None)
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        assert path.is_relative_to(proc) or path.is_relative_to(sys)
        assert path.name in {
            "boot_id",
            "uptime",
            "meminfo",
            "memory",
            "stat",
            "cgroup",
            "smaps_rollup",
        }
        assert path != proc / "23" / "smaps_rollup"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    row = Collector(proc, sys).sample()["rows"][0]
    assert [entry["pid"] for entry in row["top"]] == list(range(22, 12, -1))

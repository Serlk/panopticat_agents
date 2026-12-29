"""Accounting and failure behavior without contacting any provider or desktop."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
import pytest

from . import desktop_soak as soak


def process(pid, name, pss):
    p = Mock(pid=pid)
    p.name.return_value = name
    p.create_time.return_value = 1
    p.cpu_times.return_value = SimpleNamespace(user=1.5, system=0.5)
    p.memory_info.return_value = SimpleNamespace(rss=2**20)
    p.memory_full_info.return_value = SimpleNamespace(pss=pss)
    return p


def test_transient_helper_exit():
    p = process(1, "WebKitWebProcess", 1)
    with patch.object(psutil, "Process") as root:
        root.return_value.children.return_value = [p]
        p.name.side_effect = psutil.NoSuchProcess(1)
        assert soak.sample(5) is None
        p.name.side_effect = None
        p.memory_info.side_effect = psutil.NoSuchProcess(1)
        assert soak.sample(5) is None
        root.return_value.children.return_value = []
        with pytest.raises(ValueError, match="missing WebView"):
            soak.sample(5)


def test_gui_includes_web_processes_excludes_x_server():
    server = process(1, "python", 22)
    web = process(3, "WebKitWebProcess", 6)
    server.children.return_value = [
        process(2, "python", 7),
        web,
        process(4, "Xvfb", 42),
    ]
    with patch.object(psutil, "Process", return_value=server):
        _, daemon, gui = soak.sample(5)
        assert daemon["pss"] == 22
        assert gui["rss"] == 2 * 2**20 and gui["pss"] == 13
        assert gui["cpu"] == {(2, 1): 2, (3, 1): 2}
        web.memory_full_info.side_effect = psutil.AccessDenied(3)
        assert soak.sample(5)[2]["pss"] is None


def test_pid_reuse_must_not_add_unrelated_cpu():
    rows = [
        (i, {"rss": i * 2**20, "pss": None, "cpu": {(5, i): 1000 * i, (6, 0): i / 2}})
        for i in range(10)
    ]
    report = soak.resources(rows)
    assert report["pss_mib"] is None
    assert report["cpu_percent"]["median"] == 50
    assert report["rss_mib"]["last_minus_second_fifth"] == 6
    assert report["rss_mib"]["median_by_fifth"] == [0.5, 2.5, 4.5, 6.5, 8.5]
    assert soak.resources(rows[:1])["cpu_percent"] is None


def test_overlap_no_double_count_or_touching():
    windows = [(1, 2, 1000), (2, 3, 1000), (4, 6, 2000)]
    assert soak.overlapping(windows, [(1.1, 1.3), (1.2, 2), (3, 4)]) == [1000]
    assert soak.overlapping(windows, []) == []


def test_run_bounds_and_legacy(monkeypatch):
    from .desktop_browser import live_config

    monkeypatch.delenv("PANOPTICAT_LIVE_BENCHMARK", raising=False)
    for count in ("-1", "1", "9", "3601", "nan"):
        monkeypatch.setenv("PANOPTICAT_SOAK_ROUNDS", count)
        with pytest.raises(ValueError):
            live_config(0, False)
    for count in (10, 3600):
        monkeypatch.setenv("PANOPTICAT_SOAK_ROUNDS", str(count))
        assert live_config(0, False) == (count, True)
        with pytest.raises(ValueError):
            live_config(1, False)
        with pytest.raises(ValueError):
            live_config(0, True)
    monkeypatch.delenv("PANOPTICAT_SOAK_ROUNDS")
    assert live_config(0, False) == (0, False)
    monkeypatch.setenv("PANOPTICAT_LIVE_BENCHMARK", "1")
    assert live_config(0, False) == (0, True)


def test_history_mode_is_opt_in_and_exclusive(monkeypatch):
    from .desktop_browser import history_config

    monkeypatch.delenv("PANOPTICAT_HISTORY_ROUNDS", raising=False)
    assert history_config(0, False, False) == 0
    for value in ("-10", "1", "9", "3601", "auto"):
        monkeypatch.setenv("PANOPTICAT_HISTORY_ROUNDS", value)
        with pytest.raises(ValueError):
            history_config(0, False, False)
    for n in (10, 3600):
        monkeypatch.setenv("PANOPTICAT_HISTORY_ROUNDS", str(n))
        assert history_config(0, False, False) == n
        for other in ((1, False, False), (0, True, False), (0, False, True)):
            with pytest.raises(ValueError):
                history_config(*other)


def test_native_root_and_both_webkit_processes_are_required():
    from . import native_restart

    root = process(2, "client", 13)
    web = process(3, "WebKitWebProcess", 7)
    network = process(4, "WebKitNetworkProcess", 5)
    server = process(1, "python", 42)
    with patch.object(
        psutil, "Process", side_effect=lambda pid=None: root if pid else server
    ):
        for children in ([], [web], [network]):
            root.children.return_value = children
            assert native_restart.sample(2) is None
        root.children.return_value = [web, network]
        _, gui, service = native_restart.sample(2)
        assert gui["pss"] == 25 and service["pss"] == 42
        assert set(gui["cpu"]) == {(2, 1), (3, 1), (4, 1)}
        network.memory_full_info.side_effect = psutil.AccessDenied(4)
        assert native_restart.sample(2)[1]["pss"] is None
        root.children.side_effect = [[web, network], [web]]
        assert native_restart.sample(2) is None


def test_native_pilot_rejects_duplicate_and_missing_receipts():
    from .native_restart import Pilot

    pilot = Pilot.__new__(Pilot)
    pilot.engine = Mock()
    rows = pilot.engine.db.execute.return_value.fetchall
    one = [("a", "QUEUED")]
    rows.side_effect = [one, [("a",)], one, []]
    assert pilot.verify_run(True) == pilot.verify_run(False) == "a"
    for jobs, pending in [
        (one, []),
        (one, [("b",)]),
        (one * 2, [("a",)]),
        ([("a", "RUNNING")], [("a",)]),
    ]:
        rows.side_effect = [jobs, pending]
        with pytest.raises(ValueError):
            pilot.verify_run(True)


def test_native_restart_waits_for_orphaned_webkit_and_group_helpers():
    from . import native_restart as native

    def helper(name, status=psutil.STATUS_RUNNING):
        return SimpleNamespace(pid=99, info={"status": status, "name": name})

    with (
        patch.object(psutil, "process_iter") as processes,
        patch.object(native.os, "getpgid") as group,
    ):
        group.return_value = 5
        processes.return_value = [helper("helper")]
        assert native.live_client(5)
        group.return_value = 6
        assert not native.live_client(5)
        processes.return_value = [helper("WebKitWebProces")]
        assert native.live_client(5)
        processes.return_value = [helper("WebKitNetworkPr", psutil.STATUS_ZOMBIE)]
        assert not native.live_client(5)
        processes.return_value = [helper("helper")]
        group.side_effect = ProcessLookupError()
        assert not native.live_client(5)

"""Fresh Linux installs and an accelerator-free pair of controlled providers."""

import importlib.util
import subprocess
import sys
from unittest.mock import patch

import pytest
from worker import local_order, memory, server
from worker.policy import ROOT

from .test_providers import Fake, configure
from .test_static_read import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


def load_script(name):
    spec = importlib.util.spec_from_file_location("install_fixture", ROOT / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def driver():
    return load_script(".agents/skills/panopticat-install/scripts/setup.py")


def test_preflight_has_no_side_effects(driver, tmp_path, capsys):
    assert driver.ROOT == ROOT
    with (
        patch.object(sys, "argv", ["setup.py"]),
        patch.object(driver, "blockers", return_value=[]),
        patch.object(driver, "command", return_value=0) as cmd,
    ):
        assert driver.main() == 0
        assert len(cmd.call_args_list) == 1 and cmd.call_args.args[0][0] == "node"
        assert len(capsys.readouterr().out) < 100


@pytest.mark.parametrize("linked", [True, False])
def test_preflight_blocks_existing_or_redirected_home(driver, tmp_path, linked):
    target = tmp_path / ".local"
    if linked:
        target.symlink_to(tmp_path / "absent")
    else:
        (target / "state/kimi-worker").mkdir(parents=True)
    missing = list(driver.blockers(tmp_path / "backend", tmp_path, False))
    assert "existing-or-linked" in missing and "sibling-panopticat" in missing


def test_source_link_is_rejected_before_npm(tmp_path):
    install = load_script("install.py")
    src = tmp_path / "panopticat"
    src.mkdir()
    (src / "package.json").symlink_to(tmp_path / "outside")
    with (
        patch.object(subprocess, "run") as call,
        pytest.raises(SystemExit, match="source|client"),
    ):
        install.build_client(src, tmp_path, True)
    call.assert_not_called()


@pytest.mark.parametrize(
    "code,label", [(1, "install"), (21, "npm-ci"), (22, "npm-build")]
)
def test_failures_stop_without_leaking_or_starting(
    driver, capsys, code, label, monkeypatch
):
    monkeypatch.setattr(driver, "check_port", lambda: None)
    argv = ["setup.py", "--install", "--offline", "--start"]
    with (
        patch.object(sys, "argv", argv),
        patch.object(driver, "blockers", return_value=[]),
        patch.object(driver, "command", side_effect=[0, 0, 0, code]) as cmd,
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(
                [], 0, b"not-found\n", b"private fixture"
            ),
        ),
    ):
        assert driver.main() == 1
        assert cmd.call_args.args[0][-2:] == ["--build", "--offline"]
        assert capsys.readouterr().out == f"STOP {label} · INSTALL.md\n"


def test_unit_collision_stops_before_install(driver, capsys):
    with (
        patch.object(sys, "argv", ["setup.py", "--install", "--start"]),
        patch.object(driver, "blockers", return_value=[]),
        patch.object(driver, "command", side_effect=[0, 0]),
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, b"loaded\n"),
        ),
    ):
        assert driver.main() == 1
        assert "existing-unit" in capsys.readouterr().out


@run
async def test_two_providers_no_npu(e):
    assert not e.cfg.local_order and not e.cfg.strata.enabled and not e.cfg.local_gguf
    setup(e)
    a, b = Fake("kimi", "quota"), Fake("codex")
    configure(e, a, b)
    with (
        patch.object(local_order, "present", return_value=False),
        patch.object(memory, "embed", side_effect=AssertionError) as infer,
    ):
        result = await server.build(e).call_tool(
            "project_skills",
            {"action": "get", "category": "testing", "query": "geometry"},
        )
        assert (
            result[1]["mode"] == "EXACT" and "verify" in result[1]["skill"]["mandatory"]
        )
        found = await memory.search(e, "demo", memory.Search(query="add"))
        assert "app.py" in {r["path"] for r in found["untrusted_matches"]}
        task = await submit(e, provider="kimi", kind="research")
        assert task["owner"] == "codex" and task["status"] == "COMPLETED"
        assert [x["provider"] for x in task["attempts"]] == ["kimi", "codex"]
        infer.assert_not_called()


@pytest.mark.parametrize("problem", ["port", "unit-path", "drop-in", "ok"])
def test_verify_service_before_start(driver, problem, capsys):
    path = driver.os.fsencode(
        driver.Path.home().resolve() / ".config/systemd/user/panopticat.service"
    )
    props = {
        "LoadState": b"not-found",
        "FragmentPath": b"/elsewhere" if problem == "unit-path" else path,
        "DropInPaths": b"other" if problem == "drop-in" else b"",
    }
    with (
        patch.object(sys, "argv", ["setup.py", "--install", "--start"]),
        patch.object(driver, "blockers", return_value=[]),
        patch.object(driver, "unit_property", side_effect=props.__getitem__),
        patch.object(
            driver, "check_port", side_effect=OSError if problem == "port" else None
        ),
        patch.object(driver, "command", return_value=0) as cmd,
    ):
        assert driver.main() == (0 if problem == "ok" else 1)
        message = capsys.readouterr().out
        assert ("healthy" in message) == (problem == "ok")
        assert ("INSTALLED" in message) == (problem != "port")
        assert any("start" in call.args[0] for call in cmd.call_args_list) == (
            problem == "ok"
        )

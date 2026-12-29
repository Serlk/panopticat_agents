"""Owner CLI end-to-end replay, temporary HOME and a networkless CPU unit only."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from worker.policy import ROOT, require

from .test_mcp_experiment import call, proposal
from .test_system import fixture


def unit(home, task, receipt):
    # An explicit throwaway HOME prevents the user manager from supplying
    # the operator's real registration, config or state to this test.
    command = [
        "/usr/bin/systemd-run",
        "--user",
        "--pipe",
        "--collect",
        "--wait",
        "--quiet",
    ]
    for field in (
        "MemoryMax=200000000",
        "MemorySwapMax=0",
        "LimitCORE=0",
        "UMask=0077",
        "NoNewPrivileges=yes",
        "RestrictAddressFamilies=AF_UNIX AF_NETLINK",
        "TasksMax=72",
        "CPUQuota=200%",
        "RuntimeMaxSec=180",
        "OOMPolicy=kill",
        "WorkingDirectory=" + str(ROOT),
    ):
        command += ["-p", field]
    command += [
        "--setenv=HOME=" + str(home),
        "--setenv=TMPDIR=" + str(home),
        "--setenv=TEST_ISOLATION=1",
        "--setenv=PYTHONHASHSEED=0",
        sys.executable,
        "-B",
        "-s",
        "-m",
        "tests.mcp_cache_pilot",
        "--registered",
        task,
        receipt,
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, timeout=195, check=True)
    require(0 < len(result.stdout) <= 65536, "unexpected result size")
    return result.stdout


def temporary_config(home, e):
    directory = home / ".config/kimi-worker"
    directory.mkdir(parents=True, mode=0o700)
    cfg = (
        (ROOT / "config.example.toml")
        .read_text()
        .replace('"~/.local/state/kimi-worker"', json.dumps(str(e.root)))
        .replace('"~/.local/share/kimi-worker-demo"', json.dumps(str(e.cwd)))
        .replace('# providers = ["kimi"]', 'providers = ["codex","kimi"]')
    )
    (directory / "config.toml").write_text(cfg)


async def main():
    require(os.environ.get("TEST_ISOLATION") == "1" and os.getuid() != 0, "test-only")
    with tempfile.TemporaryDirectory() as d:
        home = Path(d)
        e = fixture(home)
        try:
            t = await proposal(e)
            ready = await call(e, t, "register")
            temporary_config(home, e)
            args = home, t["task_id"], ready["receipt"]
            first = await asyncio.to_thread(unit, *args)
            state = await call(e, t)
            data = json.loads(first)
            require(
                data["plan"] == ready["receipt"]
                and state["aggregate"] == data["aggregate"]
                and [v["status"] for v in state["events"]]
                == ["READY", "STARTED", "RECORDED"]
                and data["digest"] == state["events"][-1]["digest"],
                "unbound aggregate",
            )
            require(
                first == await asyncio.to_thread(unit, *args)
                and await call(e, t) == state,
                "duplicate run",
            )
            print(json.dumps(data["aggregate"]))
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

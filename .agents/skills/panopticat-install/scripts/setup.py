"""Small, non-interactive first-install driver. Only fixed stage names leave the process."""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUTPUTS = (
    ".local/share/kimi-worker",
    ".local/state/kimi-worker",
    ".config/kimi-worker/config.toml",
    ".local/bin/kimi-worker-admin",
    ".local/bin/panopticat",
    ".config/systemd/user/panopticat.service",
)


def blockers(root, home, start):
    if sys.platform != "linux" or not os.getuid():
        yield "linux-desktop-user"
    if sys.version_info[:2] != (3, 14):
        yield "python3.14"
    ui = root.parent / "panopticat"
    if ui.is_symlink() or not all(
        (ui / f).is_file()
        for f in ("package-lock.json", "package.json", "src/main.tsx")
    ):
        yield "sibling-panopticat"
    if any(
        (home / f).resolve() != home / f or os.path.lexists(home / f) for f in OUTPUTS
    ):
        yield "existing-or-linked"
    for cmd in ("git", "uv", "node", "npm", "/usr/bin/bwrap", "/usr/bin/prlimit"):
        if not shutil.which(cmd):
            yield Path(cmd).name
    if not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
        yield "cgroup-v2"
    if start:
        for cmd in ("systemctl", "curl"):
            if not shutil.which(cmd):
                yield cmd


def command(cmd, timeout=30):
    return subprocess.run(
        cmd,
        check=False,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    ).returncode


def run(cmd, timeout=30):
    return command(cmd, timeout) == 0


def unit_property(name):
    result = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            f"--property={name}",
            "--value",
            "panopticat.service",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    if result.returncode and not (
        name == "LoadState" and result.stdout.strip() == b"not-found"
    ):
        raise ValueError
    return result.stdout.strip()


def check_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 8765))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    if args.start and not args.install:
        parser.error("--start requires --install")
    home = Path.home().resolve()
    installed = False
    step = "preflight"
    try:
        missing = list(blockers(ROOT, home, args.start))
        if missing:
            print("BLOCKED", ",".join(missing))
            return 2
        step = "node-version"
        if not run(
            [
                "node",
                "-e",
                "const [a,b]=process.versions.node.split('.').map(Number);process.exit(+(a<20||a===20&&b<19||a===21||a===22&&b<12))",
            ]
        ):
            raise ValueError
        if not args.install:
            print("READY base · no provider login tested · NPU optional")
            return 0
        if args.start:
            step = "systemd-user"
            if not run(["systemctl", "--user", "show", "--property=Version"]):
                raise ValueError
            step = "existing-unit"
            if unit_property("LoadState") != b"not-found":
                raise ValueError
            step = "port-8765"
            check_port()
        step = "checks"
        if not run([sys.executable, "-I", "checks.py"]):
            raise ValueError
        step = "install"
        result = command(
            [
                sys.executable,
                "-I",
                "install.py",
                "--build",
                *(["--offline"] if args.offline else []),
            ],
            timeout=None,
        )
        if result:
            step = {21: "npm-ci", 22: "npm-build"}.get(result, "install")
            raise ValueError
        installed = True
        if args.start:
            step = "daemon-reload"
            if not run(["systemctl", "--user", "daemon-reload"]):
                raise ValueError
            step = "unit-path"
            expected = home / ".config/systemd/user/panopticat.service"
            if unit_property("FragmentPath") != os.fsencode(expected) or unit_property(
                "DropInPaths"
            ):
                raise ValueError
            step = "port-before-start"
            check_port()
            step = "start"
            if not run(["systemctl", "--user", "start", "panopticat.service"]):
                raise ValueError
            step = "health"
            for _ in range(20):
                if run(
                    [
                        "systemctl",
                        "--user",
                        "is-active",
                        "--quiet",
                        "panopticat.service",
                    ]
                ) and run([home / ".local/bin/panopticat", "health"], timeout=3):
                    break
                time.sleep(0.5)
            else:
                raise ValueError
        print(
            "INSTALLED",
            "healthy" if args.start else "not started",
            "· grants=0 · MCP unchanged",
        )
        return 0
    except (OSError, ValueError, subprocess.SubprocessError):
        print("INSTALLED · STOP" if installed else "STOP", step, "· INSTALL.md")
        return 1


if __name__ == "__main__":
    sys.exit(main())

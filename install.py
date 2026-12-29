"""Fresh Linux installation. No service activation, agent login or project grant."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="use the local uv cache only"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="build the sibling client in a temporary directory",
    )
    args = parser.parse_args()
    if not os.getuid():
        raise SystemExit("Install as the desktop user")
    os.umask(0o077)
    home = Path.home().resolve()
    root = Path(__file__).resolve().parent
    ui = root.parent / "panopticat"
    web = ui / "dist"
    uv = shutil.which("uv")
    if not uv or (not args.build and not (web / "index.html").is_file()):
        raise SystemExit("Build the sibling panopticat client and install uv first")
    dest = home / ".local/share/kimi-worker"
    cfg = home / ".config/kimi-worker/config.toml"
    ctl = home / ".local/bin/panopticat"
    admin = ctl.with_name("kimi-worker-admin")
    unit = home / ".config/systemd/user/panopticat.service"
    manifest = (
        home / ".local/state/kimi-worker-backups" / time.strftime("%Y%m%d-%H%M%S")
    )
    settings = [cfg, ctl, admin, unit]
    for path in [*settings, dest, manifest, home / ".local/state/kimi-worker"]:
        if path.resolve() != path or os.path.lexists(path):
            raise SystemExit(
                f"Existing installation or symlink. See INSTALL.md. Refusing {path.name}"
            )
    with tempfile.TemporaryDirectory(prefix="panopticat-build-") as tmp:
        if args.build:
            try:
                web = build_client(ui, Path(tmp), args.offline)
            except subprocess.CalledProcessError as exc:
                raise SystemExit(21 if exc.cmd[1] == "ci" else 22) from exc
        install(root, web, home, uv, dest, settings, manifest, args.offline)


def build_client(ui, tmp, offline):
    """Build only the web client. Do not remove the user's node_modules or dist."""
    for name in (
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "vite.config.ts",
        "index.html",
        "src",
    ):
        path = ui / name
        if path.resolve() != path or any(p.is_symlink() for p in path.rglob("*")):
            raise SystemExit("Unexpected client link")
        if name == "src":
            shutil.copytree(path, tmp / name)
        else:
            shutil.copyfile(path, tmp / name)
    subprocess.run(
        [
            "npm",
            "ci",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            *(["--offline"] if offline else []),
        ],
        cwd=tmp,
        check=True,
    )
    subprocess.run(["npm", "run", "build"], cwd=tmp, check=True)
    return tmp / "dist"


def install(root, web, home, uv, dest, settings, manifest, offline):
    cfg, ctl, admin, unit = settings
    if not (web / "index.html").is_file():
        raise SystemExit("Missing client build")
    for directory in (
        web,
        root / "worker",
        root / "skills",
        root / "tests",
        root / "docs",
    ):
        if directory.resolve() != directory or any(
            p.is_symlink() for p in directory.rglob("*")
        ):
            raise SystemExit("Unexpected source link")
    created = []
    dest.mkdir(mode=0o700, parents=True)
    try:
        for directory in ("worker", "skills", "tests", "docs"):
            shutil.copytree(
                root / directory,
                dest / directory,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "test_install_skill.py"
                ),
            )
        for name in (
            "config.example.toml",
            "entry.py",
            "maintenance.py",
            "observe.py",
            "checks.py",
            "requirements.lock",
            "lora-cpu.lock",
            "LICENSE",
        ):
            if (root / name).is_symlink():
                raise SystemExit("Unexpected source link")
            shutil.copyfile(root / name, dest / name)
        shutil.copytree(web, dest / "web")
        python = dest / ".venv/bin/python"
        subprocess.run(
            [
                uv,
                "venv",
                "--offline",
                "--no-project",
                "--python",
                "/usr/bin/python3",
                ".venv",
            ],
            cwd=dest,
            check=True,
        )
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                *(["--offline"] if offline else []),
                "-r",
                "requirements.lock",
            ],
            cwd=dest,
            check=True,
        )
        text = (dest / "config.example.toml").read_text().split(
            "[allowed_projects.demo]", 1
        )[0] + "[allowed_projects]\n"
        if any(
            (root / name).is_symlink() for name in ("panopticat", "panopticat.service")
        ):
            raise SystemExit("Unexpected source link")
        files = [
            (cfg, text, 0o600),
            (ctl, (root / "panopticat").read_text(), 0o700),
            (
                admin,
                '#!/bin/sh\nbase="$HOME/.local/share/kimi-worker"\nexec "$base/.venv/bin/python" -I "$base/entry.py" admin "$@"\n',
                0o700,
            ),
            (unit, (root / "panopticat.service").read_text(), 0o600),
        ]
        for path, body, mode in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as f:
                created.append(path)
                f.write(body)
                os.fchmod(f.fileno(), mode)
        subprocess.run(
            [
                python,
                "-I",
                "-c",
                "import sys; sys.path.insert(0,sys.argv[1]); from worker import daemon,policy; c=policy.load(); assert not (c.allowed_projects or c.registered_cloud_providers or c.local_order or c.strata.enabled)",
                str(dest),
            ],
            cwd=dest,
            check=True,
        )
        manifest.mkdir(parents=True, mode=0o700)
        (manifest / "manifest.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in created
                },
                indent=2,
            )
        )
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        shutil.rmtree(dest)
        raise
    print("Installed. Manifest", manifest)
    print("Run systemctl --user daemon-reload and panopticat start")


if __name__ == "__main__":
    main()

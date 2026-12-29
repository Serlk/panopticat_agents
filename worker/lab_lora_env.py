"""Owner-installed CPU wheels. No installation or dependency resolution in daemon."""

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from . import lab_registry as reg
from .policy import ROOT, require

LOCK = ROOT / "lora-cpu.lock"
DRIVER = ROOT / "worker/lab_lora_cpu.py"
RUNTIME = Path.home() / ".local/share/panopticat-lab/torch-314"


def fingerprint(directory):
    """Include compiled libraries and Python files. Do not follow links."""
    require(directory.resolve() == directory, "unsafe runtime")
    dig = hashlib.sha256()
    for path in [directory, *sorted(directory.rglob("*"))]:
        st = path.lstat()
        require(
            st.st_uid == os.getuid()
            and not st.st_mode & 0o022
            and (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)),
            "unsafe runtime entry",
        )
        if stat.S_ISREG(st.st_mode):
            with path.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            dig.update(reg.encode([path.relative_to(directory).as_posix(), checksum]))
    return dig.hexdigest()


def stamp():
    marker = reg.regular(RUNTIME / "seal.json", 1024)
    info = json.loads(marker, object_pairs_hook=reg.unique)
    require(
        type(info) is dict
        and info.get("lock") == reg.sha(LOCK.read_bytes())
        and RUNTIME.resolve() == RUNTIME
        and (RUNTIME / "packages").is_dir()
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 14),
        "unsupported CPU runtime",
    )
    return reg.sha(
        reg.encode(
            [
                sys.version,
                platform.machine(),
                platform.release(),
                reg.sha(DRIVER.read_bytes()),
                reg.sha(marker),
            ]
        )
    )


def available():
    try:
        stamp()
        return True
    except (OSError, ValueError, RuntimeError, TypeError):
        return False


def verify():
    expected = json.loads(
        reg.regular(RUNTIME / "seal.json", 1024), object_pairs_hook=reg.unique
    )
    require(
        stamp() and expected["packages"] == fingerprint(RUNTIME / "packages"),
        "runtime changed",
    )


def install():
    require(
        sys.platform == "linux"
        and sys.version_info[:2] == (3, 14)
        and platform.machine() == "x86_64",
        "requires Linux x86_64 Python 3.14",
    )
    os.umask(0o077)
    RUNTIME.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(
        RUNTIME.resolve() == RUNTIME
        and not RUNTIME.exists()
        and not RUNTIME.parent.stat().st_mode & 0o077,
        "use a new private location",
    )
    with tempfile.TemporaryDirectory(dir=RUNTIME.parent) as tmp:
        base = Path(tmp) / "cpu"
        base.mkdir()
        target = base / "packages"
        subprocess.run(
            [
                "/usr/bin/uv",
                "--no-config",
                "pip",
                "install",
                "--no-build",
                "--no-python-downloads",
                "--no-compile-bytecode",
                "--link-mode",
                "copy",
                "--require-hashes",
                "--python",
                "/usr/bin/python3",
                "--default-index",
                "https://pypi.org/simple",
                "--target",
                str(target),
                "-r",
                str(LOCK),
            ],
            check=True,
            env={"HOME": str(Path.home()), "PATH": "/usr/bin"},
            cwd=tmp,
        )
        # uv creates its own advisory lock with mode 0666 even under umask 077.
        lock = target / ".lock"
        if lock.exists():
            require(
                stat.S_ISREG(lock.lstat().st_mode) and lock.stat().st_nlink == 1,
                "unsafe lock",
            )
            lock.chmod(0o600)
        (base / "seal.json").write_bytes(
            reg.encode(
                {"packages": fingerprint(target), "lock": reg.sha(LOCK.read_bytes())}
            )
        )
        base.rename(RUNTIME)
    print("CPU environment fingerprint", stamp())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    if parser.parse_args().install:
        install()
    else:
        verify()
        print("Verified", stamp())

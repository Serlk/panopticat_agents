"""Optional, owner-installed Parquet reader for private numeric Lab imports."""

import asyncio
import io
import os
import platform
import sys
import tempfile
import zipfile
from pathlib import Path

from . import lab_registry as reg
from . import profiles, runtime
from .lab_lora_env import fingerprint
from .policy import ROOT, require

# PyPI pyarrow-27.0.0-cp314-cp314-manylinux_2_28_x86_64.whl.
WHEEL = "074845e705ba9f56a4ddbdd602a4e94ec55bce4c2c1055ac59112dfd43e76927"
TREE = "c6a3de15d393c3f6574d69e6aa2d51e21df9bbb6ca53d4dabb16c173f50857ad"
READER = ROOT / "worker/lab_parquet_reader.py"
PACKAGES = Path.home() / ".local/share/panopticat-lab/pyarrow-27-cp314"
INVALID = 65


class Unavailable(RuntimeError):
    """Installation or sandbox failure. Do not consume a dataset version."""


def supported():
    require(
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and sys.implementation.cache_tag == "cpython-314",
        "unsupported Parquet platform",
    )


def verify():
    supported()
    require(
        not PACKAGES.stat().st_mode & 0o077 and fingerprint(PACKAGES) == TREE,
        "untrusted decoder",
    )


def install(wheel):
    """No network, package manager, dynamic dependency resolution or import hooks."""
    supported()
    data = reg.regular(wheel, 64 * 1024**2)
    require(reg.sha(data) == WHEEL, "unexpected wheel")
    parent = PACKAGES.parent
    parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(
        parent.resolve() == parent
        and parent.stat().st_uid == os.getuid()
        and not parent.stat().st_mode & 0o077
        and not os.path.lexists(PACKAGES),
        "private empty destination required",
    )
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        target = Path(tmp) / "packages"
        target.mkdir(mode=0o700)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            keep = [
                n
                for n in archive.namelist()
                if "/tests/" not in n and "/include/" not in n
            ]
            archive.extractall(target, keep)
        require(fingerprint(target) == TREE, "incorrect installation")
        target.rename(PACKAGES)


def decode(e, project, raw):
    """Run only from the synchronous owner import, outside SQLite transactions."""
    try:
        verify()
        # Owner CLI has a Store only. Resolving provider grants isn't part of import.
        _, policy = profiles.stored(e, project)
        cfg = e.cfg.model_copy(deep=True)
        if policy.task_timeout_seconds is not None:
            cfg.task_timeout = min(cfg.task_timeout, policy.task_timeout_seconds)
        limits = cfg.resource_limits
        cfg.resource_limits = type(limits).model_validate(
            {
                k: min(v, policy.resources.get(k, v))
                for k, v in limits.model_dump().items()
            }
        )
        bound = min(reg.BOUND, cfg.bound)
        require(len(raw) <= bound, "input exceeds project budget")
        driver = reg.regular(READER, 64 * 1024)
        cfg._tools = ["python3"]
        r = cfg.resource_limits
        r.memory_mb = min(384, r.memory_mb)
        r.cpu_percent = min(100, r.cpu_percent)
        r.processes = min(16, r.processes)
        r.disk_mb = min(8, r.disk_mb)
        # Pin the exact reader bytes before launch, including across source updates.
        with tempfile.TemporaryDirectory(prefix="pc-parquet-") as directory:
            snapshot = Path(directory) / "reader.py"
            snapshot.write_bytes(driver)
            args = runtime.base(cfg, python_only=True) + [
                "--ro-bind",
                str(PACKAGES),
                "/arrow",
                "--ro-bind",
                str(snapshot),
                "/reader.py",
                "--remount-ro",
                "/",
                "/usr/bin/python3",
                "-I",
                "-S",
                "-B",
                "/reader.py",
            ]
            code, out, _ = asyncio.run(
                runtime.run(cfg, args, raw, bound, min(12, cfg.task_timeout))
            )
    except (
        runtime.Failure,
        MemoryError,
        TimeoutError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise Unavailable("Parquet runtime unavailable") from exc
    if code == INVALID:
        raise ValueError("invalid Parquet")
    if code != 0:
        raise Unavailable("Parquet decoder stopped")
    if not 0 < len(out) <= bound:
        raise Unavailable("invalid decoder response")
    return out, {
        "pyarrow": "27.0.0",
        "wheel_sha256": WHEEL,
        "reader_sha256": reg.sha(driver),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Install a pinned local PyArrow wheel or verify the reader"
    )
    parser.add_argument("--install-wheel", type=Path)
    options = parser.parse_args()
    try:
        if options.install_wheel:
            os.umask(0o077)
            install(options.install_wheel)
        verify()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
        parser.error("Parquet runtime missing, unsupported or untrusted")
    print("Verified local PyArrow 27.0.0")

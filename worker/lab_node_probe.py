"""Passive Linux inventory. Run with system python -I -S -B, without importing ML stacks."""

import ast
import hashlib
import json
import os
import platform
import re
import sys
import sysconfig
from pathlib import Path

MIB = 1024**2
PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "triton",
    "bitsandbytes",
    "flash_attn",
    "safetensors",
    "onnxruntime",
)
VERSION = r"[0-9]+(?:\.[0-9]+){0,4}(?:(?:a|b|rc|\.post|\.dev|[-+])[0-9a-z.]+)?"


def read(path, cap=4096):
    try:
        with path.open("rb") as f:
            raw = f.read(cap + 1)
        if len(raw) <= cap:
            return raw.decode("utf8").strip()
    except (OSError, UnicodeError):
        pass
    return ""


def integer(path, scale=1):
    raw = read(path, 64)
    return int(raw) // scale if raw.isdecimal() and len(raw) <= 20 else None


def version(value):
    return (
        value
        if isinstance(value, str) and len(value) <= 40 and re.fullmatch(VERSION, value)
        else None
    )


def libraries(site):
    result = {name: None for name in PACKAGES}
    # File names are advisory. Never run site hooks, setup code, or a device query.
    try:
        wheels = sorted(p.name for p in site.glob("*.dist-info"))
    except OSError:
        wheels = []
    for name in PACKAGES:
        found = [
            n[len(name) + 1 : -10] for n in wheels if n.lower().startswith(name + "-")
        ]
        if len(found) == 1:
            result[name] = version(found[0])
    try:
        tree = ast.parse(read(site / "torch/version.py", 8192))
        fields = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
            elif isinstance(stmt, ast.AnnAssign):
                target = stmt.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in {
                "__version__",
                "hip",
                "cuda",
            }:
                if target.id in fields or not isinstance(stmt.value, ast.Constant):
                    return result, "UNKNOWN", None
                fields[target.id] = stmt.value.value
        torch = version(fields.get("__version__"))
        if torch and (
            not result["torch"] or torch.split("+")[0] == result["torch"].split("+")[0]
        ):
            result["torch"] = torch
            if version(fields.get("hip")) and fields.get("cuda", 1) is None:
                return result, "HIP", fields["hip"]
            if version(fields.get("cuda")) and fields.get("hip", 1) is None:
                return result, "CUDA", None
            if fields.get("hip", 1) is None and fields.get("cuda", 1) is None:
                return result, "CPU", None
    except (SyntaxError, ValueError, RecursionError):
        pass
    return result, "UNKNOWN", None


def architecture(root):
    # A KFD target has a numeric major, minor and stepping. Associate by DRM render minor.
    targets = {}
    for props in (root / "class/kfd/kfd/topology/nodes").glob("*/properties"):
        fields = dict(
            re.findall(
                r"^(drm_render_minor|gfx_target_version) ([0-9]{1,6})$",
                read(props, 16384),
                re.MULTILINE,
            )
        )
        code = int(fields.get("gfx_target_version", 0))
        if code and "drm_render_minor" in fields and code % 100 < 16:
            targets[fields["drm_render_minor"]] = (
                f"gfx{code // 10000}{(code // 100) % 100:x}{code % 100:x}"
            )
    return targets


def cards(root):
    result = []
    targets = architecture(root)
    for card in sorted((root / "class/drm").glob("card[0-9]*")):
        if not re.fullmatch("card[0-9]+", card.name):
            continue
        dev = card / "device"
        if read(dev / "vendor") != "0x1002":
            continue
        renders = [p.name[7:] for p in (dev / "drm").glob("renderD[0-9]*")]
        device = read(dev / "device")
        result.append(
            {
                "pci": device if re.fullmatch("0x[0-9a-f]{4}", device) else None,
                "gfx": targets.get(renders[0]) if len(renders) == 1 else None,
                "driver": "amdgpu"
                if (dev / "driver").resolve().name == "amdgpu"
                else "UNKNOWN",
                "vram_mib": integer(dev / "mem_info_vram_total", MIB),
                "used_mib": integer(dev / "mem_info_vram_used", MIB),
                "busy_pct": integer(dev / "gpu_busy_percent"),
                "render_access": len(renders) == 1
                and os.access("/dev/dri/renderD" + renders[0], os.R_OK | os.W_OK),
            }
        )
    return result


def collect():
    osinfo = platform.freedesktop_os_release()
    distro = osinfo.get("ID", "")
    kernel = platform.release().split("-")[0]
    memory = dict(
        re.findall(
            r"^(MemTotal|MemAvailable):\s+(\d+) kB$",
            read(Path("/proc/meminfo"), 16384),
            re.MULTILINE,
        )
    )
    disk = os.statvfs(Path.home())
    libs, backend, hip = libraries(Path(sysconfig.get_path("purelib")))
    return {
        "os": distro
        if distro
        in {
            "arch",
            "ubuntu",
            "rhel",
            "debian",
            "fedora",
            "sles",
            "opensuse",
            "linuxmint",
        }
        else "other",
        "release": version(osinfo.get("VERSION_ID")),
        "kernel": version(kernel),
        "kernel_build": hashlib.sha256(platform.release().encode()).hexdigest(),
        "python": version(platform.python_version()),
        "cpu": os.cpu_count(),
        "ram_mib": int(memory["MemTotal"]) // 1024,
        "free_mib": int(memory["MemAvailable"]) // 1024,
        "disk_mib": disk.f_bavail * disk.f_frsize // MIB,
        "gpus": cards(Path("/sys")),
        "kfd_access": os.access("/dev/kfd", os.R_OK | os.W_OK),
        "rocm": version(read(Path("/opt/rocm/.info/version"), 64))
        or version(read(Path("/opt/rocm/.info/version-dev"), 64)),
        "hip": hip,
        "backend": backend,
        "packages": libs,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"v": 1, "nonce": sys.argv[1], "inventory": collect()}, allow_nan=False
        )
    )

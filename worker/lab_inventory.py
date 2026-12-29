"""Operator-run system inventory. No execution grant, no worker or HTTP transport."""

import argparse
import asyncio
import ipaddress
import json
import math
import os
import re
import secrets
import signal
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import lab_node_probe as probe
from . import lab_registry as reg
from .policy import Strict, require

TTL = 300
CAP = 8192
SCRIPT = Path(probe.__file__)
LABEL = r"compute-[0-9]{2}"
Version = Annotated[str, Field(max_length=40, pattern="^" + probe.VERSION + "$")]
Size = Annotated[int, Field(ge=0, le=2**40)]


class GPU(Strict):
    pci: Annotated[str, Field(pattern=r"^0x[a-f0-9]{4}$")] | None
    gfx: Annotated[str, Field(pattern=r"^gfx[0-9a-f]{3,5}$")] | None
    driver: Literal["amdgpu", "UNKNOWN"]
    vram_mib: Size | None
    used_mib: Size | None
    busy_pct: int | None = Field(ge=0, le=100)
    render_access: bool

    @model_validator(mode="after")
    def valid(self):
        require(
            self.vram_mib is None
            or self.used_mib is None
            or self.used_mib <= self.vram_mib,
            "invalid memory",
        )
        return self


class Inventory(Strict):
    os: Literal[
        "arch",
        "ubuntu",
        "rhel",
        "debian",
        "fedora",
        "sles",
        "opensuse",
        "linuxmint",
        "other",
    ]
    release: Version | None
    kernel: Version | None
    kernel_build: reg.Digest
    python: Version
    cpu: int | None = Field(ge=1, le=65536)
    ram_mib: Size
    free_mib: Size
    disk_mib: Size
    gpus: list[GPU] = Field(max_length=16)
    kfd_access: bool
    rocm: Version | None
    hip: Version | None
    backend: Literal["HIP", "CPU", "CUDA", "UNKNOWN"]
    packages: dict[str, Version | None]

    @model_validator(mode="after")
    def valid(self):
        require(
            self.free_mib <= self.ram_mib
            and self.ram_mib > 0
            and self.packages.keys() == set(probe.PACKAGES)
            and (self.backend == "HIP") == bool(self.hip)
            and (self.backend == "UNKNOWN" or self.packages["torch"] is not None),
            "inconsistent inventory",
        )
        return self

    def fingerprint(self):
        # Exclude load and remaining capacity, both of which vary between checks.
        obj = self.model_dump(exclude={"disk_mib", "free_mib", "gpus"})
        obj["gpus"] = [
            g.model_dump(exclude={"used_mib", "busy_pct"}) for g in self.gpus
        ]
        return reg.sha(reg.encode(obj))

    def blockers(self):
        reasons = []
        if not self.gpus:
            reasons.append("NO_AMD_DEVICE")
        elif len(self.gpus) != 1:
            reasons.append("DEVICE_SELECTION_REQUIRED")
        elif not (
            self.gpus[0].render_access
            and self.gpus[0].gfx
            and self.gpus[0].driver == "amdgpu"
        ):
            reasons.append("DEVICE_UNVERIFIED")
        if not self.kfd_access:
            reasons.append("KFD_DENIED")
        if self.backend != "HIP":
            reasons.append("TORCH_" + self.backend)
        if not self.rocm:
            reasons.append("ROCM_VERSION_UNKNOWN")
        # A passive inventory cannot establish the matrix, runtime or exclusivity.
        return reasons + ["MATRIX_UNVERIFIED", "NO_GPU_TEST", "NO_EXCLUSIVE_LEASE"]


def parse(raw, nonce):
    require(0 < len(raw) <= CAP, "invalid probe size")
    obj = json.loads(raw, object_pairs_hook=reg.unique)
    require(
        isinstance(obj, dict)
        and set(obj) == {"v", "nonce", "inventory"}
        and type(obj["v"]) is int
        and obj["v"] == 1
        and obj["nonce"] == nonce,
        "unexpected probe response",
    )
    return Inventory.model_validate(obj["inventory"])


def command(target, identity, nonce):
    require(re.fullmatch("[a-f0-9]{32}", nonce), "bad challenge")
    cmd = ["/usr/bin/python3", "-I", "-S", "-B", "-", nonce]
    if target is None:
        require(identity is None, "local identity not allowed")
        return cmd
    require(
        re.fullmatch(r"[a-z_][a-z0-9_-]{0,30}@[0-9.]{7,15}", target), "invalid endpoint"
    )
    address = ipaddress.IPv4Address(target.split("@")[1])
    require(
        any(
            address in ipaddress.ip_network(cidr)
            for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        ),
        "only private LAN endpoints",
    )
    ssh = [
        "/usr/bin/ssh",
        "-F",
        "/dev/null",
        "-T",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "IdentityAgent=none",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ConnectTimeout=5",
    ]
    if identity is not None:
        require(
            re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", identity),
            "invalid identity name",
        )
        ssh += ["-i", str(Path.home() / ".ssh" / identity)]
    return [*ssh, target, *cmd]


async def observe(target=None, identity=None):
    nonce = secrets.token_hex(16)
    argv = command(target, identity, nonce)
    code = SCRIPT.read_bytes()
    require(len(code) <= 32768, "unexpected probe")
    p = await asyncio.create_subprocess_exec(
        *argv,
        stdin=-1,
        stdout=-1,
        stderr=-3,
        limit=CAP,
        cwd="/",
        env={"PATH": "/usr/bin", "HOME": str(Path.home()), "LANG": "C.UTF-8"},
        start_new_session=True,
    )
    try:
        async with asyncio.timeout(12):
            p.stdin.write(code)
            await p.stdin.drain()
            p.stdin.close()
            buf = bytearray()
            while chunk := await p.stdout.read(CAP + 1 - len(buf)):
                buf.extend(chunk)
                require(len(buf) <= CAP, "output limit")
            require(await p.wait() == 0, "probe failed")
            result = parse(bytes(buf), nonce)
            return result, reg.sha(code)
    finally:
        if p.returncode is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            async with asyncio.timeout(2):
                while await p.stdout.read(CAP):
                    pass
                await p.wait()


def begin(e, node, target):
    require(re.fullmatch(LABEL, node), "invalid node")
    mode = "SSH" if target else "LOCAL"
    binding = reg.sha(reg.encode([mode, target]))
    ticket = secrets.token_hex(16)
    with e.transaction():
        old = e.db.execute(
            "SELECT endpoint FROM lab_inventory WHERE node=?", (node,)
        ).fetchone()
        require(not old or old[0] == binding, "different endpoint")
        e.db.execute(
            """INSERT INTO lab_inventory VALUES(?,?,?,?,?,?,'CHECKING',NULL)
        ON CONFLICT(node) DO UPDATE SET ticket=excluded.ticket,observed=excluded.observed,
        script=NULL,status='CHECKING',body=NULL""",
            (node, binding, mode, ticket, time.time(), None),
        )
        e.emit(
            "LAB_NODE_PROBE_STARTED", source="lab", agent=node, key="start-" + ticket
        )
    return ticket


def finish(e, node, ticket, result):
    inventory, script = result if result else (None, None)
    body = reg.encode(inventory.model_dump()).decode() if inventory else None
    status = "OBSERVED" if inventory else "UNAVAILABLE"
    with e.transaction():
        updated = e.db.execute(
            """UPDATE lab_inventory SET status=?,body=?,script=?,observed=?
            WHERE node=? AND ticket=? AND status='CHECKING'""",
            (status, body, script, time.time(), node, ticket),
        )
        require(updated.rowcount == 1, "superseded probe")
        e.emit(
            "LAB_NODE_PROBE_COMPLETED",
            source="lab",
            agent=node,
            key="end-" + ticket,
            payload={"status": status},
        )


async def refresh(e, node, target=None, identity=None):
    # Reject bad destinations before touching the last observation.
    command(target, identity, "0" * 32)
    ticket = begin(e, node, target)
    result = None
    try:
        result = await observe(target, identity)
    finally:
        finish(e, node, ticket, result)
    return snapshot(e, node)


def snapshot(e, node):
    require(re.fullmatch(LABEL, node), "invalid node")
    row = e.db.execute(
        "SELECT mode,observed,status,body,script FROM lab_inventory WHERE node=?",
        (node,),
    ).fetchone()
    require(row, "unregistered node")
    mode, at, state, body, script = row
    if (
        mode not in ("LOCAL", "SSH")
        or type(at) not in (int, float)
        or not math.isfinite(at)
        or not 0 < at < 1e11
        or state not in ("CHECKING", "UNAVAILABLE", "OBSERVED", "STALE")
    ):
        return {
            "id": node,
            "mode": "UNKNOWN",
            "observed_at": None,
            "training": False,
            "status": "INVALID",
            "blockers": ["SNAPSHOT_INVALID"],
        }
    result = {"id": node, "mode": mode, "observed_at": at, "training": False}
    age = time.time() - at
    if not 0 <= age < (15 if state == "CHECKING" else TTL):
        state = "STALE"
    if state == "OBSERVED":
        try:
            require(script == reg.sha(SCRIPT.read_bytes()), "outdated probe")
            require(
                isinstance(body, str) and 0 < len(body) <= CAP, "invalid stored reply"
            )
            inv = Inventory.model_validate(
                json.loads(body, object_pairs_hook=reg.unique)
            )
            return result | {
                "status": state,
                "probe": script,
                "fingerprint": inv.fingerprint(),
                "inventory": inv.model_dump(),
                "blockers": inv.blockers(),
            }
        except (ValueError, TypeError, OSError, RecursionError):
            state = "INVALID"
    return result | {"status": state, "blockers": ["SNAPSHOT_" + state]}


def listing(e):
    return [
        snapshot(e, node)
        for (node,) in e.db.execute(
            "SELECT node FROM lab_inventory ORDER BY node LIMIT 100"
        )
        if isinstance(node, str) and re.fullmatch(LABEL, node)
    ]


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", metavar="USER@LAN_IPV4")
    parser.add_argument("--identity", metavar="BASENAME")
    parser.add_argument("--save", metavar="compute-NN")
    args = parser.parse_args()
    try:
        if args.save:
            result = asyncio.run(
                refresh(Store(load()), args.save, args.ssh, args.identity)
            )
        else:
            inv, digest = asyncio.run(observe(args.ssh, args.identity))
            result = {
                "inventory": inv.model_dump(),
                "fingerprint": inv.fingerprint(),
                "probe": digest,
                "blockers": inv.blockers(),
                "training": False,
            }
        print(json.dumps(result, allow_nan=False))
    except Exception:  # noqa: BLE001 - never echo endpoint, paths or untrusted SSH data
        parser.error(
            "Probe unavailable. Check node binding, SSH host trust and system Python."
        )


if __name__ == "__main__":
    main()

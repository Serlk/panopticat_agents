"""Operator-enrolled, single-shot text tasks. Never contact an unguarded Ollama."""

import asyncio
import contextlib
import contextvars
import json
import os
import signal
import stat
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import memory, profiles, registry
from .adapters import AgentProvider
from .policy import Strict, require

client_check = contextvars.ContextVar("p100_client", default=None)
BRIDGE = Path.home() / ".local/bin/panopticat-p100"
MODEL = "gpt-oss:20b"
STATUS = {
    "ready",
    "busy",
    "locked",
    "power",
    "thermal_stop",
    "hardware",
    "cooling",
    "cooldown",
    "incomplete",
    "invalid",
    "state",
    "blocked",
    "telemetry",
    "ram",
    "not_ready",
    "model",
    "inference",
    "unconfirmed",
    "timeout",
}


class Brief(Strict):
    action: Literal["classify", "extract", "context"]
    question: str = Field(min_length=1, max_length=200)
    lines: list[str] = Field(min_length=1, max_length=24)

    def wire(self):
        require(
            all(
                0 < len(x) <= 300 and memory.safe(x)
                for x in [self.question, *self.lines]
            ),
            "unsafe or oversized excerpt",
        )
        shaped = {"question": self.question, "records": dict(enumerate(self.lines, 1))}
        require(
            len(json.dumps(shaped, ensure_ascii=False).encode()) <= 1800,
            "short excerpt only",
        )
        return self.model_dump_json().encode()


def installed():
    try:
        info = BRIDGE.lstat()
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and info.st_nlink == 1
            and stat.S_IMODE(info.st_mode) == 0o700
            and BRIDGE.resolve() == BRIDGE
        )
    except (OSError, RuntimeError):
        return False


async def exchange(body, check):
    require(installed(), "P100 guard required")
    process = await asyncio.create_subprocess_exec(
        str(BRIDGE),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "LANG": "C"},
        cwd="/",
        start_new_session=True,
        limit=4096,
    )
    line = asyncio.create_task(process.stdout.readline())
    try:
        check()
        process.stdin.write(body + b"\n")
        await process.stdin.drain()
        # A non-PTY SSH disconnect need not kill the remote Python process.
        # Keep the server lease alive only while the original client is eligible.
        while not line.done():
            done, _ = await asyncio.wait([line], timeout=0.8)
            if not done:
                check()
                try:
                    process.stdin.write(b".")
                    await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    break
        response = await line
        process.stdin.close()
        require(
            response and len(response) <= 2048 and not await process.stdout.read(1),
            "invalid P100 reply",
        )
        require(await process.wait() == 0, "P100 guard unavailable")
        return json.loads(response)
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        line.cancel()
        await asyncio.gather(line, return_exceptions=True)
        while await process.stdout.read(4096):
            pass
        await process.wait()


def parse(data, size):
    require(isinstance(data, dict), "invalid P100 reply")
    state = data.get("status")
    require(isinstance(state, str) and state in STATUS | {"ok"}, "invalid P100 status")
    result = {"status": state}
    temp = data.get("temperature")
    if type(temp) is int and 0 < temp < 150:
        result["temperature"] = temp
    if state == "ok":
        require(type(temp) is int and 0 < temp < 70 and size, "no temperature proof")
        ids = data.get("indices")
        require(
            isinstance(ids, list)
            and len(ids) <= 4
            and all(type(i) is int and 1 <= i <= size for i in ids)
            and len(set(ids)) == len(ids)
            and data.get("label") in ("error", "warning", "info", "unknown")
            and (ids or data["label"] == "unknown"),
            "invalid P100 evidence",
        )
        result.update(indices=ids, label=data["label"], verified=False)
        for k, name, cap in (
            ("prompt_eval_count", "input_tokens", 4096),
            ("eval_count", "output_tokens", 128),
        ):
            if type(data.get(k)) is int and 0 <= data[k] <= cap:
                result[name] = data[k]
    if state == "ready":
        require(
            not size and type(temp) is int and 0 < temp < 70, "invalid P100 readiness"
        )
    return result


class P100(AgentProvider):
    billing = "local"
    quality = 1
    capabilities = frozenset({"short_text", "structured"})

    def __init__(self):
        super().__init__("p100", "Tesla P100 · Ollama")
        self.consulting = None
        self.last = 0
        self.state = "UNKNOWN"

    def models(self, cfg):
        return [MODEL]

    def probe(self, cfg):
        if not installed():
            return "GUARD_REQUIRED"
        if self.consulting:
            return "BUSY"
        if time.monotonic() - self.last > 20:
            return "UNKNOWN"
        return self.state

    async def status(self):
        if not installed() or self.consulting:
            return self.probe(None)
        try:
            async with asyncio.timeout(9):
                info = parse(await exchange(b'{"action":"status"}', lambda: None), 0)
            self.state = info["status"].upper()
        except (ValueError, OSError, TimeoutError, RecursionError):
            self.state = "PROVIDER_UNAVAILABLE"
        self.last = time.monotonic()
        return self.state


def pinned(e, pid):
    from .admin import identity
    from .strata_access import resolve

    row = e.providers.read("p100-root/" + pid)
    if row.get("revoked") or not row.get("pin"):
        return False
    try:
        x = resolve(e, pid)
        grant = e.cfg.allowed_projects.get(pid)
        key = identity(x.root)
        return (
            row["pin"] == x.pin
            and not os.path.lexists(e.root / ("deny-" + key))
            and (
                not grant
                or (
                    grant.root == x.root
                    and (not grant.identity or key == grant.identity)
                )
            )
        )
    except (ValueError, OSError, RuntimeError):
        return False


def allowed(e, pid, *, automatic=False):
    row = e.providers.read("p100-root/" + pid)
    if row.get("revoked") or e.archived(pid):
        return False
    p = profiles.stored(e, pid)[1]
    if (
        p.lifecycle_stage in ("PAUSED", "ARCHIVED")
        or "p100" in p.forbidden_providers
        or (p.allowed_providers is not None and "p100" not in p.allowed_providers)
        or "p100" not in p.role_providers.get("researcher", ["p100"])
    ):
        return False
    if row.get("pin"):
        if not pinned(e, pid):
            return False
    elif (
        pid not in e.cfg.allowed_projects
        or not registry.permit(e, pid)
        or not e.providers.data_allowed({"project": pid}, "p100")
    ):
        return False
    if automatic:
        return e.daemon and e.providers.read("p100/automatic").get("enabled") is True
    # The caller is the trusted Codex client. A local grant cannot authorize
    # cloud handoff, even by way of returning selected line numbers.
    if registry.permit(e, pid):
        return e.providers.data_allowed({"project": pid}, "codex", client=True)
    return (
        pid not in e.cfg.allowed_projects
        and not p.local_only
        and "codex" not in p.forbidden_providers
        and (p.allowed_providers is None or "codex" in p.allowed_providers)
    )


async def consult(e, req, *, live_config=False):
    pid = registry.current(e)
    require(pid, "registered project required")
    return await _run(e, pid, req, live_config=live_config)


async def _run(e, pid, req, *, live_config, admission=None):
    root = registry.verify(e, pid)
    a = e.providers.adapters["p100"]
    data = req.wire()

    def check():
        if validate_client := client_check.get():
            validate_client()
        if live_config:
            from .policy import load

            require(load() == e.cfg, "configuration changed")
        settings = e.providers.options("p100")
        require(
            settings["enabled"]
            and not settings["paused"]
            and (not settings["draining"] or a.consulting == pid)
            and not e.options()["paused"]
            and not e.options()["force_codex"]
            and not e.closing
            and registry.verify(e, pid) == root
            and (admission is not None or registry.boundary(e, e.cwd) == root)
            and allowed(e, pid, automatic=admission is not None),
            "P100 project permission required",
        )

        if admission is not None:
            admission.check()

    check()
    if not installed():
        return {"status": "guard_required"}
    if a.consulting:
        return {"status": "busy"}
    with e.consultation_slot(pid, "p100") as admitted:
        if not admitted:
            return {"status": "busy"}
        if admission is not None:
            check()
            if not admission.claim():
                return {"status": "skipped"}
        a.consulting = pid
        meta = {"tool": "p100_brief", "action": req.action}
        receipt = {}
        if admission is not None:
            meta.update(automatic=True, replay={"ticket": admission.ticket})
            receipt = {
                "t": admission.subject,
                "agent": "p100",
                "key": f"p100-finish:{admission.ticket}",
            }
        outcome = {"status": "unconfirmed"}
        released = False
        try:
            e.emit("TOOL_STARTED", project=pid, source="p100", payload=meta)
            async with asyncio.timeout(175):
                response = await exchange(data, check)
                outcome = parse(response, len(req.lines))
                if admission is not None and outcome["status"] == "ok":
                    from .usage import p100_runtime

                    runtime = p100_runtime(response.get("runtime"))
                    if runtime:
                        # Keep the operator receipt out of the public brief, SSE
                        # and TOOL_STARTED. Only the matching finish carries it.
                        meta = meta | {
                            "replay": {
                                "ticket": admission.ticket,
                                "runtime": admission.runtime_key(runtime),
                            }
                        }
            check()
            released = outcome["status"] == "ok"
            return outcome
        except (ValueError, OSError, TimeoutError, RecursionError, KeyError):
            return {"status": "unconfirmed"}
        finally:
            a.consulting = None
            if e.providers.options("p100")["draining"]:
                e.providers.save("provider/p100", draining=False, enabled=False)
            a.last = time.monotonic()
            a.state = (
                "COOLDOWN" if outcome["status"] == "ok" else outcome["status"].upper()
            )
            e.emit(
                "TOOL_COMPLETED",
                **receipt,
                project=pid,
                source="p100",
                payload=meta
                | {"released": released}
                | {
                    k: outcome[k]
                    for k in ("status", "temperature", "input_tokens", "output_tokens")
                    if k in outcome
                },
            )

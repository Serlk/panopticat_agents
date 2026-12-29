"""Opt-in local-node verification. Synthetic inputs only. No project data or model management."""

import asyncio
import subprocess
import sys

from worker import policy, strata_mode
from worker.runtime import Failure
from worker.strata import (
    CHAT,
    SCHEMA,
    Client,
    Report,
    build,
    credential,
    dialogue,
    parse,
)
from worker.strata_profiles import DEPLOYMENTS


class IdleNode:
    """Observe only. This maintenance check never calls ai, standby, load or unload."""

    def __init__(self, model):
        self.model = model
        self.status = {}

    async def poll(self, force=True):
        self.status = await strata_mode.command("status")

    def admission(self, *, existing=True):
        d = self.status
        return not (
            DEPLOYMENTS[self.model].accepts(d)
            and d["service"] == "active"
            and d["mode"] == "ai"
            and d["loaded"]
            and not d["manual"]
            and not d["game"]
            and d["queued"] == 0
            and d["active"] == 0
        )


async def main():
    if not __debug__ or sys.argv[1:] != ["--both-schedulers-stopped"]:
        raise Failure("maintenance_required")
    state = await asyncio.to_thread(
        subprocess.check_output,
        [
            "systemctl",
            "--user",
            "show",
            "panopticat.service",
            "-p",
            "ActiveState",
            "--value",
        ],
        timeout=5,
    )
    options = policy.load().strata
    if (
        state.strip() != b"inactive"
        or not options.enabled
        or options.fence_node_id
        or options.admission_bridge
    ):
        raise Failure("mode_blocked")
    c = Client(credential(), 90, options=options)
    c.node = IdleNode(options.model)
    await c.node.poll()
    if c.node.admission():
        raise Failure("mode_blocked")
    print("preflight", c.model, sorted((await c.inspect()).keys()), flush=True)
    msg = [{"role": "user", "content": "6 times 7? Reply only 42."}]

    async def plain():
        r = await c.request(CHAT, build(msg, meter=c), effects=True)
        assert r["choices"][0]["message"]["content"].strip() == "42"

    await plain()
    print("plain ok", flush=True)
    assert (
        await c.request(CHAT, build(msg, stream=True, meter=c), effects=True)
    ).strip() == "42"
    print("SSE ok", flush=True)
    r = await c.request(
        CHAT,
        build(
            [{"role": "user", "content": 'Return JSON object {"summary":"42"}'}],
            schema=SCHEMA,
            meter=c,
            effort="high" if "high" in c.deployment[1] else None,
        ),
        effects=True,
    )
    assert (
        Report.model_validate(parse(r["choices"][0]["message"]["content"])).summary
        == "42"
    )
    print("JSON schema ok", flush=True)
    calls = []

    async def fake(cmd):
        calls.append(cmd)
        if cmd.startswith("git ls-files"):
            return {"output": "demo.txt"}
        if cmd == "head -c 4096 -- demo.txt":
            return {"output": "green"}
        raise Failure("tool")

    _, one, _ = await dialogue(
        c,
        "Call read_file exactly once for demo.txt and report its color as your summary.",
        fake,
        lambda: None,
        2,
    )
    assert calls == ["head -c 4096 -- demo.txt"] and "green" in one["summary"].lower()
    print("single tool ok", flush=True)
    calls.clear()
    _, out, _ = await dialogue(
        c,
        "Call list_files first. Next use read_file on the returned filename. Report the color in that file as your summary.",
        fake,
        lambda: None,
        5,
    )
    assert (
        len(calls) == 2
        and calls[0].startswith("git ls-files")
        and calls[1] == "head -c 4096 -- demo.txt"
        and "green" in out["summary"].lower()
    )
    print("two tool calls ok", flush=True)

    async def stop(_):
        raise asyncio.CancelledError

    try:
        await c.request(
            CHAT,
            build(
                [{"role": "user", "content": "Count from one to one hundred"}],
                stream=True,
                meter=c,
            ),
            on_text=stop,
            effects=True,
        )
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError
    for _ in range(20):
        await asyncio.sleep(1)
        await c.node.poll()
        if not c.node.admission():
            break
    await c.inspect()
    await plain()
    print("cancel then plain ok", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as ex:  # noqa: BLE001 - never echo raw node errors
        print(type(ex).__name__, getattr(ex, "reason", "invalid response"))
        raise SystemExit(1) from None

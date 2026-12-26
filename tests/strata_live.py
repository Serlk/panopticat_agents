"""Opt-in local-node verification. Synthetic inputs only. No project data or model management."""

import asyncio

from worker.runtime import Failure
from worker.strata import (
    CHAT,
    MODEL,
    SCHEMA,
    Client,
    Report,
    build,
    credential,
    dialogue,
    parse,
)


async def main():
    c = Client(credential(), 60)
    print("preflight", MODEL, sorted((await c.inspect()).keys()), flush=True)
    msg = [{"role": "user", "content": "6 times 7? Reply only 42."}]

    async def plain():
        r = await c.request(CHAT, build(msg))
        assert "42" in r["choices"][0]["message"]["content"]

    await plain()
    print("plain ok", flush=True)
    assert "42" in await c.request(CHAT, build(msg, stream=True))
    print("SSE ok", flush=True)
    r = await c.request(
        CHAT,
        build(
            [{"role": "user", "content": 'Return JSON object {"summary":"42"}'}],
            schema=SCHEMA,
        ),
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

    _, out, _ = await dialogue(
        c,
        "Call list_files first. Next use read_file on the returned filename. Report the color in that file as your summary.",
        fake,
        lambda: None,
        5,
    )
    assert len(calls) == 2 and "green" in out["summary"].lower()
    print("two tool calls ok", flush=True)

    async def stop(_):
        raise asyncio.CancelledError

    try:
        await c.request(
            CHAT,
            build(
                [{"role": "user", "content": "Count from one to one hundred"}],
                stream=True,
            ),
            on_text=stop,
        )
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError
    await plain()
    print("cancel then plain ok", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as ex:  # noqa: BLE001 - never echo raw node errors
        print(type(ex).__name__, getattr(ex, "reason", "invalid response"))
        raise SystemExit(1) from None

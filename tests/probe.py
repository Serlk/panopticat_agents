import asyncio

from worker import runtime as r
from worker.policy import ROOT, load


async def main():
    c = load(ROOT / "config.example.toml")
    args = r.base(c) + [
        "--ro-bind",
        str(ROOT / "worker/inside.py"),
        "/inside.py",
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "/inside.py",
    ]
    code, out, err = await r.run(
        c,
        args,
        b'{"files":{},"limit":1000,"command":"id; echo ok","readonly":true}',
        2048,
        20,
    )
    print(code, out[:150], err[:400])
    print(await r.offline(c, {}, test=["python3", "-c", "print(42)"]))


asyncio.run(main())

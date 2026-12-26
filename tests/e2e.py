"""One real model task using only an ephemeral, synthetic fixture."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

from worker import runtime

from .test_system import fixture, submit


async def main():
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        e.cfg.task_timeout = 120
        run = runtime.run

        async def observed(*args, **kwargs):
            code, out, err = await run(*args, **kwargs)
            if "/kimi" in args[1]:
                print("carrier", code, len(out), "stderr bytes", len(err))
                if code:
                    import re

                    for pat in [
                        b"read-only",
                        b"permission denied",
                        b"failed to",
                        b"not found",
                        b"not logged",
                        b"login",
                        b"network",
                        b"certificate",
                        b"unauthorized",
                        b"api.key",
                        b"unknown",
                        b"invalid",
                        b"agent",
                        b"model",
                        b"oauth",
                        b"timeout",
                        b"quota",
                        b"session",
                        b"write",
                        b"config",
                        b"provider",
                        b"bwrap",
                        b"denied",
                        b"ep[e]rm",
                        b"ENOENT",
                        b"EROFS",
                        b"credentials",
                        b"refresh",
                        b"lock",
                        b"mkdir",
                        b"busy",
                        b"access",
                        b"request",
                        b"symlink",
                        b"storage",
                        b"fetch",
                        b"connection",
                        b"refused",
                        b"auth",
                        b"invalid_grant",
                        b"error",
                    ]:
                        if re.search(pat, err, re.IGNORECASE):
                            print(pat.decode())
                else:
                    import json

                    for line in out.splitlines()[-4:]:
                        event = json.loads(line)
                        print(list(event), event.get("type"), event.get("role"))
            return code, out, err

        with patch.object(runtime, "run", observed):
            t = await submit(e, paths=["app.py"])
        print(
            "state",
            t["status"],
            t.get("reason"),
            "command exit",
            t.get("last_command_exit"),
            "session",
            bool(t.get("sid")),
        )
        if t["status"] != "REVIEW_PENDING":
            raise SystemExit(1)
        i = t["task_id"]
        print(
            "correct edit:",
            b"a+b"
            in __import__("worker.trees", fromlist=["raw"])
            .raw(e.data(t)[1]["app.py"])
            .replace(b" ", b""),
        )
        print("independent test exit", (await e.test(i))["exit"])


asyncio.run(main())

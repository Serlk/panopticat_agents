"""Two disposable launcher processes with real hooks, STDIO and Unix peer checks.

A copy of the interpreter stands in for the native client. Its only inputs are
the local test scripts. No Codex session, installed hook, model or live socket.
"""

import json
import os
import shutil
import sys
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from worker import coordination as co
from worker import ipc

from .test_coordination import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

LAUNCH = """
import sys, subprocess
from pathlib import Path
root=Path(sys.argv[1])
hook=subprocess.run(['/usr/bin/python3','-I',root/'observe.py'],input=sys.argv[2].encode(),capture_output=True,check=True)
assert b'chat-' in hook.stdout
raise SystemExit(subprocess.run([root/'.venv/bin/python','-I',root/'entry.py']).returncode)
"""


@run
async def test_real_procfs_and_two_stdio_clients(e):
    setup(e)
    source = Path(co.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sock = root / "ipc"
        client = root / ".local/bin/codex"
        client.parent.mkdir(parents=True)
        shutil.copy2(Path(sys.executable).resolve(), client)
        (root / ".venv").symlink_to(sys.prefix, target_is_directory=True)
        # Both sockets are redirected in the private fixture, never via
        # environment variables or production configuration.
        hook = (source / "observe.py").read_text()
        address = '"/run/user/" + str(os.getuid()) + "/panopticat.sock"'
        assert hook.count(address) == 2
        (root / "observe.py").write_text(hook.replace(address, repr(str(sock))))
        (root / "worker").mkdir()
        (root / "entry.py").write_text(
            f"import sys,runpy\nsys.path.insert(0,{str(source)!r})\nfrom worker import ipc\nipc.address=lambda:{str(sock)!r}\nrunpy.run_path({str(source / 'entry.py')!r},run_name='__main__')\n"
        )
        with (
            patch.object(co, "__file__", str(root / "worker/coordination.py")),
            patch.object(Path, "home", return_value=root),
        ):
            async with (
                await ipc.listen(e, sock, reload=False),
                AsyncExitStack() as stack,
            ):

                async def start(name):
                    event = json.dumps(
                        {
                            "hook_event_name": "UserPromptSubmit",
                            "session_id": name,
                            "turn_id": "one",
                            "cwd": str(e.cwd),
                        }
                    )
                    params = StdioServerParameters(
                        command=str(client),
                        args=["-I", "-B", "-c", LAUNCH, str(root), event],
                        cwd=e.cwd,
                    )
                    reader, writer = await stack.enter_async_context(
                        stdio_client(params)
                    )
                    m = await stack.enter_async_context(ClientSession(reader, writer))
                    await m.initialize()
                    return m

                async def call(m, action, **kw):
                    res = await m.call_tool(
                        "project_coordination", {"request": {"action": action, **kw}}
                    )
                    assert not res.isError, res.content
                    return res.structuredContent

                a = await start("first")
                b = await start("second")
                x = await call(a, "peers")
                y = await call(b, "peers")
                assert (
                    x["self"] != y["self"] and x["peers"][0]["recipient"] == y["self"]
                )
                assert co.origin(os.getpid()) is None
                sent = await call(
                    a,
                    "send",
                    recipient=y["self"],
                    key="fixture-req",
                    kind="interface",
                    revision=x["revision"],
                    note="Is the input ready?",
                )
                inbox = await call(b, "read")
                msg = inbox["items"][0]
                assert msg["peer"] == x["self"] and msg["seq"] == sent["seq"]
                await call(
                    b,
                    "send",
                    recipient=x["self"],
                    key="fixture-answer",
                    reply_to=msg["seq"],
                    kind="ready",
                    revision=y["revision"],
                    note="Ready for review",
                )
                await call(b, "ack", ids=[msg["seq"]])
                assert (await call(a, "read"))["items"][0]["thread"] == sent["seq"]
                assert (await call(a, "sent"))["items"][0]["ack"]

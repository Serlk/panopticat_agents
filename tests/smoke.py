"""Start the installed server via STDIO as an MCP client. No model request."""

import asyncio
import subprocess
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from worker.policy import KIMI, load, managed


def precheck():
    home = Path.home()
    release = home / ".local/share/kimi-worker"
    demo = home / ".local/share/kimi-worker-demo"
    c = load()
    cfg = managed(c.model_preferences[0]).encode()
    for cmd in (
        [KIMI, "doctor", "config", "/dev/stdin"],
        [home / ".local/bin/codex", "mcp", "get", "kimi-worker"],
    ):
        subprocess.run(
            cmd,
            check=True,
            input=cfg if cmd[0] == KIMI else b"",
            capture_output=True,
            timeout=10,
        )
    cli = subprocess.check_output([KIMI, "--help"], timeout=10).decode()
    for flag in ("--session", "--skills-dir", "--agent", "--stdin", "--output-format"):
        assert flag in cli
    return release, demo


async def main():
    release, demo = await asyncio.to_thread(precheck)
    args = StdioServerParameters(
        command=str(release / ".venv/bin/python"),
        args=["-I", str(release / "entry.py")],
        cwd=demo,
    )
    async with stdio_client(args) as streams, ClientSession(*streams) as s:
        await s.initialize()
        tools = (await s.list_tools()).tools
        assert len(tools) == 34 and all(t.outputSchema for t in tools)
        print("STDIO", len(tools), "tools")
        for name in ("kimi_health", "kimi_availability", "kimi_stats", "kimi_quota"):
            reply = await s.call_tool(name, {})
            assert not reply.isError
            if name == "kimi_health":
                assert reply.structuredContent["project"]["decision"] == "allowed"
                assert reply.structuredContent["profile_configured"]
            print(name, "OK")
        refused = await s.call_tool(
            "kimi_task",
            {"job": {"project": "forbidden", "task": "probe", "criteria": ["blocked"]}},
        )
        assert refused.isError
        print("unregistered project refused")


if __name__ == "__main__":
    asyncio.run(main())

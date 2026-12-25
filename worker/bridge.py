"""Kimi's sole MCP capability. No routes to the trusted review interface."""

import json
import socket
import sys


def respond(req):
    method = req.get("method")
    if method == "initialize":
        return {
            "protocolVersion": req["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "workspace", "version": "1.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {
            "tools": [
                {
                    "name": "execute",
                    "description": "Execute Bash in offline /work. Files persist between calls. Use for all reads, edits and tests. No host paths or services.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "maxLength": 32768}
                        },
                        "required": ["command"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
    if method == "tools/call" and req["params"]["name"] == "execute":
        with socket.socket(socket.AF_UNIX) as s:
            s.connect("/run/workspace.sock")
            s.sendall(json.dumps(req["params"]["arguments"]).encode() + b"\n")
            reply = s.makefile("rb").readline(2000000)
            return {
                "content": [{"type": "text", "text": reply.decode()}],
                "isError": not bool(reply),
            }
    raise ValueError()


for line in sys.stdin:
    r = json.loads(line)
    if "id" not in r:
        continue
    response = {"jsonrpc": "2.0", "id": r["id"]}
    try:
        response["result"] = respond(r)
    except Exception:  # noqa: BLE001 - do not leak exception data to the worker
        response["error"] = {"code": -32603, "message": "workspace unavailable"}
    print(json.dumps(response), flush=True)

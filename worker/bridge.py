"""Worker's sole MCP capability. No routes to the trusted review interface."""

import json
import socket
import sys

STATIC = sys.argv[1:] == ["--static"]


def read_tool(name, description, field, limit):
    fields = {field: {"type": "string", "maxLength": limit}}
    if field == "path":
        fields["offset"] = {"type": "integer", "minimum": 0, "maximum": 131072}
    return {
        "name": name,
        "description": description,
        "annotations": {
            "readOnlyHint": True,
            "openWorldHint": False,
            "destructiveHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": fields,
            "required": [field],
            "additionalProperties": False,
        },
    }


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
        # Only the trusted launcher can select a disposable snapshot. The
        # engine independently discards all writes in this mode.
        if STATIC:
            return {
                "tools": [
                    read_tool(
                        "read_file",
                        "Read one exact assigned relative path. Continue with next_offset until null.",
                        "path",
                        512,
                    ),
                    read_tool(
                        "read_skill",
                        "Read an assigned skill by its exact name.",
                        "name",
                        63,
                    ),
                ]
            }
        snapshot = sys.argv[1:] == ["--snapshot"]
        return {
            "tools": [
                {
                    "name": "execute",
                    "description": (
                        "Inspect or test a fresh offline copy of /work with Bash. "
                        "All writes are discarded on return. No host paths or services."
                        if snapshot
                        else "Execute Bash in offline /work. Files persist between calls. Use for all reads, edits and tests. No host paths or services."
                    ),
                    **(
                        {
                            "annotations": {
                                "readOnlyHint": True,
                                "openWorldHint": False,
                                "destructiveHint": False,
                            }
                        }
                        if snapshot
                        else {}
                    ),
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
    if method == "tools/call":
        name = req["params"]["name"]
        args = req["params"]["arguments"]
        if STATIC and name in ("read_file", "read_skill") and "tool" not in args:
            args = dict(args, tool=name)
        elif STATIC or name != "execute":
            raise ValueError
        with socket.socket(socket.AF_UNIX) as s:
            s.connect("/run/workspace.sock")
            s.sendall(json.dumps(args).encode() + b"\n")
            reply = s.makefile("rb").readline(2000000)
            return {
                "content": [{"type": "text", "text": reply.decode()}],
                "isError": not reply or "error" in json.loads(reply),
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

"""Standard library hook and managed codex exec adapter. Never retain raw input."""

import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path


def send(obj, sid=None):
    item = obj.get("item") or {}
    event = obj.get("hook_event_name") or obj.get("type")
    subagent = event in ("SubagentStart", "SubagentStop")
    if obj.get("agent_id") and not subagent:
        return
    args = {
        "kind": event,
        "turn": None if subagent else obj.get("turn_id"),
        "agent": obj.get("agent_id") if subagent else None,
        "session": sid or obj.get("session_id"),
        "id": obj.get("agent_id")
        or obj.get("tool_use_id")
        or item.get("id")
        or obj.get("turn_id"),
        "tool": obj.get("tool_name") or item.get("type"),
        "exit_code": item.get("exit_code"),
    }
    for k in ("input_tokens", "output_tokens", "cached_input_tokens"):
        args[k] = (obj.get("usage") or {}).get(k)
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(0.35)
        s.connect("/run/user/" + str(os.getuid()) + "/panopticat.sock")
        s.sendall(
            json.dumps(
                {
                    "method": "observe",
                    "cwd": obj.get("cwd") or os.getcwd(),
                    "args": args,
                }
            ).encode()
            + b"\n"
        )
        s.recv(1024)


def safe(obj, sid=None):
    try:
        send(obj, sid)
    except (ValueError, OSError, AttributeError, TypeError):
        pass


if __name__ == "__main__":
    if sys.argv[1:2] == ["exec"]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")
        }
        env["PANOPTICAT_MANAGED"] = "1"
        with subprocess.Popen(
            [Path.home() / ".local/bin/codex", "exec", "--json", "-"],
            env=env,
            stdout=-1,
        ) as p:
            sid = turn = None
            for line in p.stdout:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                sid = obj.get("thread_id", sid)
                if obj.get("type") == "turn.started":
                    turn = uuid.uuid4().hex
                obj["turn_id"] = turn
                safe(obj, sid)
                if (obj.get("item") or {}).get("type") == "agent_message":
                    print(obj["item"]["text"], flush=True)
            raise SystemExit(p.wait())
    elif not os.environ.get("PANOPTICAT_MANAGED"):
        try:
            safe(json.loads(sys.stdin.buffer.read(1048576)))
        except (ValueError, TypeError):
            pass

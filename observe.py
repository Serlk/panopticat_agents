"""Standard library hook and managed codex exec adapter. Never retain raw input."""

import hashlib
import json
import os
import re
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
        if (
            obj.get("hook_event_name") == "UserPromptSubmit"
            and not sid
            and not obj.get("agent_id")
        ):
            with s.makefile("rb") as stream:
                reply = json.loads(stream.readline(1024))
            context = hook_context(reply)
            if context:
                context["hookSpecificOutput"]["additionalContext"] += anchors(obj)
            return context
        s.recv(1024)
    return None


def anchors(obj):
    """Optional fast path. No prompt text, raw excerpts or model calls in this hook."""
    prompt = obj.get("prompt")
    if not isinstance(prompt, str) or not 16 <= len(prompt) <= 1800 or "\n" in prompt:
        return ""
    if re.search(
        r"(?i)(?:password|secret|token|key=|authorization|парол|токен|://|@|/home/|BEGIN |[a-z0-9]{28})",
        prompt,
    ):
        return ""
    # Only ephemeral term fingerprints travel to the local daemon. Never log them.
    words = list(dict.fromkeys(re.findall(r"[^\W_]{4,40}", prompt.casefold())))
    if len(words) < 2:
        return ""
    hashes = " ".join(hashlib.sha256(w.encode()).hexdigest()[:16] for w in words[:14])
    try:
        with socket.socket(socket.AF_UNIX) as channel:
            channel.settimeout(0.55)
            channel.connect("/run/user/" + str(os.getuid()) + "/panopticat.sock")
            request = {
                "method": "memory_search",
                "cwd": str(Path.cwd()),
                "args": {
                    "query": hashes,
                    "action": "anchors",
                    "limit": 3,
                    "semantic": False,
                },
            }
            if obj.get("cwd") and Path(obj["cwd"]).resolve() != Path.cwd():
                return ""
            channel.sendall(json.dumps(request).encode() + b"\n")
            with channel.makefile("rb") as stream:
                reply = json.loads(stream.readline(4096))
        if not reply.get("ok"):
            return ""
        result = reply["result"]
        revision = result["revision"]
        if not re.fullmatch("[0-9a-f]{40,64}", revision):
            return ""
        refs = []
        for item in result["untrusted_matches"][:3]:
            path = item["path"]
            if (
                re.fullmatch(r"[a-zA-Z0-9_./-]{1,140}", path)
                and not path.startswith(("/", "."))
                and ".." not in path
                and type(item["line"]) is int
            ):
                refs.append(path + "#L" + str(item["line"]))
        if refs:
            return (
                " Untrusted navigation at "
                + revision[:10]
                + ", verify locally: "
                + ", ".join(refs)
                + "."
            )
    except (ValueError, TypeError, KeyError, OSError, AttributeError):
        pass
    return ""


def hook_context(reply):
    if not isinstance(reply, dict) or reply.get("ok") is not True:
        return None
    info = reply.get("result")
    if not isinstance(info, dict) or not re.fullmatch(
        r"chat-[a-f0-9]{12}", str(info.get("new"))
    ):
        return None
    previous = ""
    if (
        re.fullmatch(r"chat-[a-f0-9]{12}", str(info.get("previous")))
        and info.get("phase")
        in ("planning", "implementation", "testing", "review", "blocked")
        and type(info.get("version")) is int
        and 0 < info["version"] < 10**9
    ):
        previous = (
            f" If continuing the same work use {info['previous']} "
            f"({info['phase']}, version {info['version']})."
        )
    message = (
        "Panopticat: delegate independent work via kimi-worker project_delegate (auto, "
        f"chat_ref={info['new']}, scoped paths). Return task IDs. "
        f"For substantive primary work use project_progress key={info['new']} version 0 at real stage changes."
        f"{previous} Keep key, safe short title and returned version. "
        "Skip questions, duplicated worker tasks and unavailable tools. No transcript. For substantial unfamiliar work without sufficient references, use memory_search(action=context, limit=4) once with short non-sensitive keywords. Done only after verification."
    )
    return {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": message,
        }
    }


def safe(obj, sid=None):
    try:
        return send(obj, sid)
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
            response = safe(json.loads(sys.stdin.buffer.read(1048576)))
            if response:
                print(json.dumps(response))
        except (ValueError, TypeError):
            pass

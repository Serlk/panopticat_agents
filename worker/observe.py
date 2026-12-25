"""Allowlist observability metadata, deliberately discard all free text."""

from .events import tag
from .policy import require

KINDS = {
    "SessionStart": "AGENT_STARTED",
    "SessionEnd": "AGENT_IDLE",
    "UserPromptSubmit": "TURN_STARTED",
    "Stop": "TURN_COMPLETED",
    "Interrupt": "INTERRUPTED",
    "PreToolUse": "TOOL_STARTED",
    "PostToolUse": "TOOL_COMPLETED",
    "SubagentStart": "AGENT_STARTED",
    "SubagentStop": "AGENT_IDLE",
    "thread.started": "AGENT_STARTED",
    "turn.started": "TURN_STARTED",
    "turn.completed": "TURN_COMPLETED",
    "turn.failed": "TASK_FAILED",
    "item.started": "TOOL_STARTED",
    "item.completed": "TOOL_COMPLETED",
    "item.updated": "TASK_PROGRESS",
    "error": "TASK_FAILED",
}
TOOLS = {
    "Bash",
    "Edit",
    "Write",
    "Read",
    "Glob",
    "Grep",
    "shell",
    "exec_command",
    "apply_patch",
    "command_execution",
    "file_change",
    "mcp_tool_call",
    "todo_list",
    "web_search",
    "collab_tool_call",
    "update_plan",
}


def record(e, cwd, args):
    event = args["kind"]
    require(event in KINDS, "unknown event")
    root = next((p for p in (cwd, *cwd.parents) if (p / ".git").is_dir()), None)
    if not root:
        return
    pid = e.register(root)
    if not pid:
        return
    sid = tag(args.get("session"))
    tool = args.get("tool", "")
    kind = KINDS[event]
    if event.startswith("item.") and tool not in TOOLS:
        return
    payload = {}
    if tool:
        payload["tool"] = tool if tool in TOOLS else "other"
        if (
            tool in {"file_change", "Write", "Edit", "apply_patch"}
            and kind == "TOOL_COMPLETED"
        ):
            kind = "FILE_CHANGED"
        if tool in {"update_plan", "todo_list"}:
            kind = "PLAN_UPDATED"
    for k in ("input_tokens", "output_tokens", "cached_input_tokens", "exit_code"):
        if type(args.get(k)) is int:
            payload[k] = args[k]
    key = tag([event, sid, args.get("id"), pid]) if args.get("id") else None
    e.emit(
        kind,
        project=pid,
        source="codex",
        agent="codex-" + (sid or "unknown")[:8],
        sid=sid,
        payload=payload,
        key=key,
    )

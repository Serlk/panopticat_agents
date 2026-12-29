"""Allowlist observability metadata, deliberately discard all free text."""

from pathlib import Path

from . import registry as projects
from . import usage
from .board import observe, report_hint
from .discovery import visible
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


def record(e, cwd, args, *, peer_pid=None):
    event = args["kind"]
    require(event in KINDS, "unknown event")
    registered = False
    root = projects.boundary(e, cwd)
    if root:
        known = e.db.execute(
            "SELECT id FROM registry WHERE root=?", (str(root),)
        ).fetchone()
        registered = bool(known)
        home = Path.home()
        if not known and root.is_relative_to(home) and not visible(root, home):
            return
        pid = known[0] if known else e.register(root, watch=True)
    else:
        registry = {
            r["root"]: r["id"] for r in e.db.execute("SELECT id,root FROM registry")
        }
        pid = next(
            (registry[str(p)] for p in (cwd, *cwd.parents) if str(p) in registry), None
        )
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
        if type(args.get(k)) is int and (k == "exit_code" or 0 <= args[k] <= 10**12):
            payload[k] = args[k]
    if event == "turn.completed":
        counters = usage.codex_counts(payload)
        for k in usage.TOKEN_FIELDS:
            payload.pop(k, None)
        payload.update(counters)
        if args.get("usage_incomplete") is True:
            payload["usage_incomplete"] = True
    turn = args.get("turn")
    if event in (
        "UserPromptSubmit",
        "Stop",
        "Interrupt",
        "turn.started",
        "turn.completed",
        "turn.failed",
    ):
        turn = turn or args.get("id")
    if (
        turn
        and sid
        and kind in ("TURN_STARTED", "TURN_COMPLETED", "INTERRUPTED", "TASK_FAILED")
    ):
        key = tag([kind, sid, turn, pid])
    else:
        key = tag([event, sid, turn, args.get("id"), pid]) if args.get("id") else None
    unread = None
    if (
        registered
        and peer_pid
        and not args.get("agent")
        and event in ("UserPromptSubmit", "Stop", "Interrupt", "SessionEnd")
    ):
        from . import coordination

        host = coordination.origin(peer_pid, hook=True)
        reference = "turn-" + tag([str(root), sid, turn]) if turn and sid else None
        unread = coordination.bind(e, host, pid, sid, reference, event)
    if key and e.db.execute("SELECT 1 FROM events WHERE dedupe=?", (key,)).fetchone():
        return
    with e.transaction():
        projects.session(e, pid, sid)
        card = observe(e, pid, sid, turn, kind, payload.get("tool"))
        e.emit(
            kind,
            card,
            project=pid,
            source="codex",
            agent="codex-" + (tag(args.get("agent")) or sid or "unknown")[:8],
            sid=sid,
            payload=payload,
            key=key,
        )

    monitor = getattr(e, "codex_memory", None)
    if monitor and peer_pid and not args.get("agent"):
        monitor.bind(peer_pid, pid, sid, card, kind)

    if not args.get("agent") and registered and event == "UserPromptSubmit" and card:
        hint = report_hint(e, pid, card)
        if hint and unread:
            hint["pending"] = unread
        return hint

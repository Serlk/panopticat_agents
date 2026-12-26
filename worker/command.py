"""Terminal client and human-only review. No CLI command is exposed to model tools."""

import argparse
import asyncio
import json
import sys
import uuid

from .engine import Engine
from .ipc import call
from .policy import load, require
from .registry import current


def main():
    parser = argparse.ArgumentParser(prog="panopticat agent")
    parser.add_argument(
        "action",
        choices=[
            "list",
            "providers",
            "submit",
            "checkpoint",
            "cancel",
            "feedback",
            "accept_plan",
            "test",
            "review",
            "approve",
            "apply",
            "restored",
        ],
    )
    parser.add_argument("target", nargs="?")
    parser.add_argument("revision", nargs="?")
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--script-name")
    parser.add_argument("--role", default="developer")
    parser.add_argument(
        "--kind", default="task", choices=["task", "analyze", "research", "plan"]
    )
    parser.add_argument("--criterion", action="append", default=[])
    parser.add_argument("--path", action="append", default=[])
    parser.add_argument("--depends-on", action="append", default=[])
    parser.add_argument("--request-id", default=uuid.uuid4().hex)
    parser.add_argument("--notes", default="")
    parser.add_argument("--priority", type=int, default=0)
    parser.add_argument("--local-only", action="store_true")
    x = parser.parse_args()
    action = x.action
    if action in (
        "list",
        "providers",
        "checkpoint",
        "cancel",
        "feedback",
        "accept_plan",
        "submit",
        "test",
    ):
        if action == "submit":
            params = {
                "action": "submit",
                "provider": x.provider,
                "role": "researcher" if x.script_name else x.role,
                "complexity": "small" if x.script_name else "normal",
                "script_name": x.script_name,
                "priority": x.priority,
                "task": x.target,
                "criteria": x.criterion,
                "kind": x.kind,
                "request_id": x.request_id,
                "paths": x.path,
                "depends_on": x.depends_on,
                "local_only": x.local_only,
            }
        else:
            params = {"action": action, "task_id": x.target or "", "notes": x.notes}
        try:
            print(
                json.dumps(
                    asyncio.run(call("agent", params)), ensure_ascii=True, indent=2
                )
            )
        except ValueError as err:
            raise SystemExit(str(err)) from None
        return
    require(sys.stdin.isatty() and sys.stdout.isatty(), "interactive terminal required")
    e = Engine(load())
    if action == "restored":
        a = e.providers.adapters[x.target]
        require(
            a.probe(e.cfg) == "CONFIGURED" and e.providers.pool(a)["reason"] == "auth",
            "verify authentication first",
        )
        require(
            input("Confirm official reauthentication by typing provider ID: ") == a.id,
            "cancelled",
        )
        if a.pool == "kimi":
            e.auth_restored()
        else:
            e.providers.save("pool/" + a.pool, state="HALF_OPEN", probe="")
        return
    i = x.target
    e.project(current(e))
    if action in ("review", "approve"):
        offset = 0
        while True:
            page = e.diff(i, offset, 6000)
            if action == "approve":
                require(x.revision == page["revision"], "wrong revision")
            print(
                json.dumps(page["untrusted_diff"], ensure_ascii=True).replace(
                    "\\n", "\n"
                )
            )
            offset = page["next_offset"]
            if offset is None:
                break
            require(input("Next page [y]? ") == "y", "cancelled")
        t = e.task(i)
        print(
            "Revision",
            page["revision"],
            "tests",
            [(test["exit"], test["revision"]) for test in t["tests"][-3:]],
        )
        if action == "approve":
            notes = input("Independent review rationale: ")
            require(
                input("Confirm approval with the first 12 digest characters: ")
                == x.revision[:12],
                "cancelled",
            )
            e._approve(i, x.revision, notes, "human")
    elif action == "apply":
        require(
            x.revision
            and input("Integrate reviewed changes? Enter full digest: ") == x.revision,
            "cancelled",
        )
        print(e.apply(i, x.revision)["commit"])

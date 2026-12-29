"""Run the sibling UI's Playwright checks against a disposable loopback app."""

import asyncio
import os
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import center, profiles, semantic_preflight, task_outputs, trees
from worker.engine import Job
from worker.observe import record
from worker.server import build
from worker.store import move

from .test_system import fixture


async def result_fixture(e, title, *, multiple=False, prior=None):
    with patch.object(e, "start"):
        task_id = e.submit(
            Job(project="demo", task=title, criteria=["Return documentation"])
        )["task_id"]
    task = e.task(task_id)
    base, _ = await e.prepare(task)
    files = {
        **base,
        "PROJECT_OVERVIEW.md": trees.encode(b"# Result\n<script>fixture</script>\n"),
    }
    if multiple:
        files["app.py"] = trees.encode(b"def add(a,b): return a+b\n")
        files["docs/" + "roadmap-" * 20 + ".md"] = trees.encode(
            b"Fixture with a long path.\n"
        )
        del files["test_app.py"]
    if not multiple:
        task["omitted"] = {"unavailable.txt": "link"}
    task["owner"] = "codex"
    move(task, "RUNNING")
    e.checkpoint(task, files)
    move(task, "COMPLETED")
    move(task, "REVIEW_PENDING")
    if multiple:
        for index, text in enumerate(
            (
                "command line",
                "first log",
                "😀<script>blocked</script>\n" + "ю" * 8100 + "\nlast line",
            )
        ):
            at = time.time()
            revision = task["result_revision"]
            blob = task_outputs.stage(e, task_id, text)
            task_outputs.publish(
                task, blob, check=index > 0, before=revision, code=0, at=at
            )
            if index:
                task["tests"].append(
                    {"at": at, "revision": revision, "exit": 0, "command": ["fixture"]}
                )
            else:
                task["artifact_count"] = 1
    if prior:
        task["related_reads"] = [
            {
                "task_id": prior,
                "classification": "RELATED_TASK",
                "differences": ["task"],
                "lexical": 0.7,
                "cosine": 0.9,
                "score": 0.81,
                "source": "NPU",
            }
        ]
        semantic_preflight.attach(task, task["related_reads"], {prior: e.get(prior)})
    e.save(task)
    return task_id


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.db.execute("DROP INDEX jobs_scoped_owner")
        e.register(e.cwd, "demo")
        watch = Path(tmp) / "watch"
        watch.mkdir()
        e.register(watch, watch=True)
        record(
            e,
            e.cwd,
            {"kind": "UserPromptSubmit", "session": "fixture", "turn": "sample"},
        )
        record(
            e,
            e.cwd,
            {
                "kind": "Stop",
                "session": "fixture",
                "turn": "sample",
                "input_tokens": 1240,
                "cached_input_tokens": 200,
                "output_tokens": 37,
            },
        )
        app = center.app_for(e, ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=0, log_level="error", access_log=False
            )
        )
        runner = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            proc = await asyncio.create_subprocess_exec(
                "node",
                "check-board.mjs",
                str(port),
                cwd=ui,
                stdout=subprocess.PIPE,
                env=os.environ,
            )
            code = (await asyncio.wait_for(proc.stdout.readline(), 20)).decode().strip()
            e.pair({"code": code, "role": "control"})
            mcp = build(e)
            e.cfg.allowed_projects["demo"].providers = ["codex"]
            for version, stage in enumerate(("implementation", "testing")):
                signal = await asyncio.wait_for(proc.stdout.readline(), 75)
                assert signal.strip() == stage.encode()
                response = await mcp.call_tool(
                    "project_progress",
                    {
                        "key": "sample-feature",
                        "title": "Fixture feature",
                        "version": version,
                        "stage": stage,
                    },
                )
                assert response[1]["version"] == version + 1 and not list(e.all())
            signal = await asyncio.wait_for(proc.stdout.readline(), 75)
            assert signal.strip() == b"results"
            e.cfg.local_order = True
            profiles.change(
                e,
                "demo",
                'schema_version=1\nproject_id="demo"\nsemantic_shadow=true\n',
                profiles.stored(e, "demo")[0],
                commit=True,
            )
            first = await result_fixture(e, "Fixture single result")
            await result_fixture(
                e, "Fixture multiple results", multiple=True, prior=first
            )
            output = await asyncio.wait_for(proc.communicate(), 75)
            print(output[0].decode())
            assert proc.returncode == 0
            results = {
                t["task"]: t for t in e.all() if t["task"].startswith("Fixture ")
            }
            for title, status in (
                ("Fixture single result", "PROPOSAL_ACCEPTED"),
                ("Fixture multiple results", "REVIEW_PENDING"),
            ):
                t = results[title]
                assert (
                    t["status"] == status and t["operator_ack"] == t["result_revision"]
                )
                assert not t.get("approval") and not t.get("reviewed")
            assert not (e.cwd / "PROJECT_OVERVIEW.md").exists()
        finally:
            server.should_exit = True
            await runner
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

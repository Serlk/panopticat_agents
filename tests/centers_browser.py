"""Paired Chromium against an isolated Panopticat service and synthetic Git repo."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import board, center, local_order, strata_access, strata_mode, trees
from worker.store import Store

from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")

    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.register(engine.cwd, "demo")
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        # Synthetic assignment history served through the real monitor endpoint.
        from .test_displacement import cohort, failure, read
        from .test_lab_metrics import put

        records = cohort() + [failure(), read(8, "kimi")]
        records[-1]["paths"] = ["other.py"]
        unknown = read(9, cost=70)
        unknown["paths"] = ["other.py"]
        unknown["attempts"][0].update(assigned_model="UNKNOWN", model="UNKNOWN")
        records.append(unknown)
        observed = read(10, cost=140)
        observed["paths"] = ["requested.py"]
        observed["attempts"][0].update(
            assigned_model="UNKNOWN",
            model="UNKNOWN",
            request_model="gpt-0-fixture",
            request_count=1,
        )
        records.append(observed)
        from worker.strata_metrics import Metrics

        local_attempt = read(12, "strata", cost=22)
        local_attempt["local_only"] = True
        local_attempt["paths"] = ["local-fixture.py"]
        local_attempt["attempts"][0]["strata_metrics"] = Metrics(
            budget_peak=8192,
            posts=2,
            replies=2,
            length_stops=1,
            pages=1,
            page_bytes=64,
            reasoning_tokens=4,
            reasoning_reports=1,
        ).counters()
        records.append(local_attempt)
        from worker import usage
        from worker.strata_profiles import GLIMMER

        engine.emit(
            "TOOL_COMPLETED",
            project="demo",
            source="strata",
            agent="strata",
            payload={
                "tool": "memory_answer",
                "usage": usage.consultation(
                    GLIMMER,
                    {
                        "client_model": usage.ClientModel("HTTP", GLIMMER),
                        "strata_metrics": Metrics(posts=1, replies=1),
                        "input_tokens": 31,
                        "output_tokens": 18,
                        "requests": 1,
                        "measured_requests": 1,
                        "complete_requests": 1,
                    },
                ),
            },
        )
        for t in records:
            t.update(
                root=str(engine.cwd),
                task="Synthetic comparison",
                criteria=["synthetic"],
                created=1,
                updated=50,
                input_bytes=0,
                output_bytes=0,
                tests=[],
                history=[],
                depends_on=[],
                model=t["owner"] + "-fixture",
            )
        # A failed local process cannot confirm delivery or authorize replay.
        interrupted = read(11, "kimi")
        interrupted.pop("operator_rating")
        interrupted.update(
            task_id="a" * 32,
            root=str(engine.cwd),
            task="Synthetic lost reply",
            workspace=str(engine.folder("a" * 32)),
            base_hash=None,
            result_revision=None,
            criteria=["synthetic"],
            kind="plan",
            phase="plan",
            created=time.time() - 10,
            updated=time.time(),
            owner="unassigned",
            reason="cli",
            status="WAITING_FOR_PROVIDER",
            input_bytes=0,
            output_bytes=0,
            depends_on=[],
            history=[],
            tests=[],
            execution_time=1,
            iterations=0,
            model="kimi-fixture",
            summary="",
        )
        interrupted["attempts"][0].update(
            failed=True,
            reason="cli",
            delivery="UNKNOWN",
            kimi_diagnostic={
                "stage": "EXIT",
                "code": 17,
                "stdout": False,
                "stderr": True,
                "hint": "DNS",
                "bridge": False,
            },
        )
        put(engine, *records, interrupted)
        from .test_p100_costs import claim, finish

        engine.emit("TASK_PROGRESS", records[0], payload={"action": "worker-check"})
        finish(engine, records[0], claim(engine, records[0]), action="extract")
        engine.emit(
            "TOOL_COMPLETED",
            project="demo",
            source="p100",
            agent="p100",
            payload={
                "tool": "p100_brief",
                "status": "ok",
                "input_tokens": 2,
                "output_tokens": 3,
            },
        )
        app_py = engine.cwd / "app.py"
        app_py.write_text(app_py.read_text() + "# centers fixture\n")
        trees.git(engine.cwd, "add", "app.py")
        trees.git(
            engine.cwd,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@localhost",
            "commit",
            "-qm",
            "centers fixture",
        )
        app_py.write_text(
            app_py.read_text()
            + '# local observation\nprofiles = {\n"cedar_turbo":{"name":"Кедр",\n"wheel_watts":130000.,"peak_nm":245.}}\n'
        )
        local = Path(tmp) / "local-grant"
        local.mkdir()
        trees.git(local, "init", "-b", "main")
        trees.git(
            local,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@localhost",
            "commit",
            "--allow-empty",
            "-m",
            "fixture",
        )
        engine.register(local, watch=True)
        engine.daemon = True
        engine.cfg.strata.enabled = True
        engine.cfg.allowed_projects["demo"].strata_readonly = True
        engine.providers.save("provider/strata", enabled=True)
        assert strata_access.enroll(engine)["granted"] == 2
        engine.providers.save("p100/automatic", enabled=True, epoch=1)
        node = strata_mode.Node(engine, engine.providers.adapters["strata"])
        node.adapter.health = "AUTH_REQUIRED"
        engine.providers.save("provider/strata", last_success=time.time() - 60)
        node.gate.path = Path(tmp) / "absent"
        node.status = strata_mode.projected(
            {
                "mode": "gaming",
                "service": "inactive",
                "profile": "compact-32.json",
                "loaded": False,
                "active": 0,
                "queued": 0,
                "manual": True,
                "game": True,
                "auto": False,
                "vram_mib": 1431.69,
                "hotspot_c": 43,
            }
        )
        node.last = time.time()
        node.record(
            "BARRIER", request=strata_mode.Change(mode="gaming", operation_id="a" * 32)
        )
        writer = Store(engine.cfg, existing=True)
        with writer.transaction():
            node.recover()
        writer.db.close()
        assert node.projection()["receipt_pending"]

        # This isolated browser fixture must never contact the host controller.
        async def offline_poll(force=False):
            node.last = time.time()

        node.poll = offline_poll
        for title in ["Check   matching title", "Check matching title"]:
            board.edit(
                engine,
                center.Action(
                    action="card_create", id="demo", card=board.Card(title=title)
                ),
            )
        # Synthetic semantic results exercise the UI without loading any weights.
        engine.cfg.local_order = True
        engine.local_status = {"state": "IDLE"}
        _, signature = local_order.snapshot(engine, "demo")
        engine.db.execute(
            "INSERT INTO local_order VALUES(?,?,?,?)",
            (
                "demo",
                signature,
                time.time(),
                json.dumps(
                    {
                        "peak": 100000000,
                        "labels": ["tests", "tests"],
                        "pairs": [[0, 1, 92]],
                    }
                ),
            ),
        )
        from worker import mcp_embeddings, query_stats

        engine.cfg.mcp_embedding_policy = "share"
        engine.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
        for tick in (0, 8, 24, 84, 300):
            mcp_embeddings.observe(
                engine, "demo", "share", b"fixture", tick, tick == 24
            )
        engine.emit(
            "RAG_CONTEXT",
            source="memory",
            project="demo",
            payload={
                "surface": "mcp",
                "mode": "SHARED",
                "duration_ms": 42,
                "selected": 1,
            },
        )

        engine.cfg.agent_rag = True
        for _ in range(6):
            query_stats.record(
                engine,
                "demo",
                "panel",
                "search",
                "Сколько результатов PrivateProbe77",
                {"mode": "BUSY", "untrusted_matches": []},
                time.monotonic() - 1.5,
            )
        with patch.object(local_order, "SOCKET", Path(tmp) / "offline.sock"):
            await serve(engine, ui, "check-centers.mjs", ("control", "read"))


async def serve(engine, ui, script, roles):
    app = center.app_for(engine, ui / "dist")
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    )
    runner = asyncio.create_task(server.serve())
    process = None
    try:
        while not server.started and not runner.done():
            await asyncio.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        center.HOST = f"127.0.0.1:{port}"
        center.ORIGIN = "http://" + center.HOST
        process = await asyncio.create_subprocess_exec(
            "node",
            script,
            str(port),
            cwd=ui,
            stdout=asyncio.subprocess.PIPE,
            env=os.environ,
        )
        for role in roles:
            code = (
                (await asyncio.wait_for(process.stdout.readline(), 80)).decode().strip()
            )
            assert code, "browser pairing code missing"
            engine.pair({"code": code, "role": role})
        output, _ = await asyncio.wait_for(process.communicate(), 40)
        print(output.decode())
        assert process.returncode == 0
    finally:
        if process and process.returncode is None:
            process.terminate()
            await process.wait()
        server.should_exit = True
        await runner
        await engine.close()
        engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

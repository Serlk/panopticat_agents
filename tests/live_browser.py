"""Measure persistent event timestamp to SSE and visible React updates on loopback."""

import argparse
import asyncio
import json
import statistics
import tempfile
from contextlib import ExitStack, aclosing
from pathlib import Path
from unittest.mock import patch

import uvicorn

from worker import center
from worker.engine import Engine
from worker.server import build

from .test_system import fixture


async def progress(e, client, n):
    before = e.events(latest=True, limit=1)
    cursor = before[0]["event_id"] if before else 0
    stage = ("implementation", "testing")[n % 2]
    result = await client.call_tool(
        "project_progress",
        {
            "key": "live-timing",
            "stage": stage,
            "version": n,
            "title": f"Timing {n}",
        },
    )
    assert result[1]["version"] == n + 1
    events = [
        row
        for row in e.events(cursor)
        if row["task_id"] == result[1]["id"]
        and row["event_type"] in ("CARD_CREATED", "CARD_UPDATED")
    ]
    assert len(events) == 1 and events[0]["sanitized_payload"]["stage"] == stage
    return events[0]


async def measure(e, writer, ui, port, args):
    proc = await asyncio.create_subprocess_exec(
        "node",
        "check-live.mjs",
        str(port),
        str(args.burst),
        "miss-last" if args.miss_last else "normal",
        cwd=ui,
        stdout=asyncio.subprocess.PIPE,
    )

    async def line():
        return (await asyncio.wait_for(proc.stdout.readline(), 25)).decode().strip()

    try:
        code = await line()
        assert code
        e.pair({"code": code, "role": "control"})
        client = build(writer)
        sse, screen = [], []
        seen = []
        for n in range(6 if not args.burst else 1):
            assert await line() == "ready"
            for seq in range(max(1, args.burst)):
                if seq:
                    await asyncio.sleep(0.075)
                index = seq if args.burst else n
                if args.workers:
                    from .monitor_workers_pilot import save_batch

                    keys = [
                        f"{i:032x}"
                        for i in (
                            args.history // 3,
                            args.history // 2,
                            args.history - index,
                        )
                    ]
                    save_batch(writer, index, keys, title=f"Timing {index}")
                    event = writer.events(latest=True, limit=1)[0]
                    assert (
                        event["task_id"] == keys[-1]
                        and event["event_type"] == "TASK_PROGRESS"
                    )
                else:
                    event = await progress(writer, client, index)
                seen.append(event["event_id"])
            reply = json.loads(await line())
            assert event["event_id"] == reply["id"]
            start = event["timestamp"] * 1000
            sse.append(round(reply["at"] - start, 2))
            screen.append(round(reply["shown"] - start, 2))
        assert await asyncio.wait_for(proc.wait(), 10) == 0
        assert min(sse) >= 0 and min(screen) >= 0 and len(e.all()) == args.history
        assert reply["seen"] == seen
        if args.reconnect:
            assert reply["opens"] >= 2
        if args.miss_last:
            assert reply["opens"] == 1
        assert reply["reads"] and reply["bytes"]
        print(
            json.dumps(
                {
                    "events": len(seen),
                    "connections": reply["opens"],
                    "external_writer": args.external,
                    "worker_writes": args.workers,
                    "withheld_last_notification": args.miss_last,
                    "timing_scope": "final_event"
                    if args.burst
                    else "individual_events",
                    "history": args.history,
                    "monitor_reads": reply["reads"],
                    "body_bytes": reply["bytes"],
                    "sse_ms": sse,
                    "visible_ms": screen,
                    "sse_median_ms": round(statistics.median(sse), 2),
                    "visible_median_ms": round(statistics.median(screen), 2),
                }
            )
        )
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, default=0)
    parser.add_argument("--burst", type=int, default=0)
    parser.add_argument(
        "--external",
        action="store_true",
        help="write through a separate SQLite connection without a wake hint",
    )
    parser.add_argument(
        "--reconnect",
        action="store_true",
        help="close the first SSE response after the first progress event",
    )
    parser.add_argument(
        "--workers",
        action="store_true",
        help="save three worker entries and emit test progress instead of changing the chat card",
    )
    parser.add_argument(
        "--miss-last",
        action="store_true",
        help="withhold the last SSE notification from React without closing the stream",
    )
    parser.add_argument(
        "--stall-first",
        action="store_true",
        help="leave the first authenticated monitor response incomplete",
    )
    args = parser.parse_args()
    if args.miss_last and (args.burst or args.reconnect or args.external):
        parser.error(
            "--miss-last requires individual local updates and an uninterrupted stream"
        )
    if args.workers and args.history < 256:
        parser.error("--workers requires --history >= 256")
    if (
        not (0 <= args.burst <= 80 and 0 <= args.history <= 10000)
        or args.reconnect
        and args.burst == 1
    ):
        parser.error("use 0..10000 jobs and 0..80 events (at least two for reconnect)")
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.register(e.cwd, "demo")
        e.cfg.allowed_projects["demo"].providers = ["codex"]
        if args.history:
            from .monitor_load_pilot import seed

            seed(e, args.history)
        app = center.app_for(e, ui / "dist")
        if args.stall_first:
            from fastapi.responses import StreamingResponse

            started = []
            disconnected = asyncio.Event()

            async def missing_tail():
                yield b'{"tasks":'
                try:
                    await asyncio.sleep(23)
                except asyncio.CancelledError:
                    disconnected.set()
                    raise

            @app.middleware("http")
            async def stall(request, call_next):
                response = await call_next(request)
                if request.url.path == "/api/monitor" and response.status_code == 200:
                    started.append(asyncio.get_running_loop().time())
                    if len(started) == 1:
                        return StreamingResponse(
                            missing_tail(), media_type="application/json"
                        )
                return response

        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=0, log_level="error", access_log=False
            )
        )
        runner = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(12):
                while not server.started:
                    if runner.done():
                        await runner
                        raise RuntimeError("fixture failed")
                    await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            with ExitStack() as stack:
                writer = e
                if args.external:
                    writer = Engine(e.cfg, e.cwd, existing=True)
                    stack.callback(writer.db.close)
                if args.reconnect:
                    stream = center.event_stream
                    closed = False

                    async def drop_once(*params):
                        nonlocal closed
                        async with aclosing(stream(*params)) as frames:
                            async for frame in frames:
                                yield frame
                                marker = (
                                    '"TASK_PROGRESS"'
                                    if args.workers
                                    else '"CARD_CREATED"'
                                )
                                if not closed and marker in frame:
                                    closed = True
                                    return

                    stack.enter_context(patch.object(center, "event_stream", drop_once))
                await measure(e, writer, ui, port, args)
                if args.stall_first:
                    assert disconnected.is_set() and len(started) >= 2
                    gap = started[1] - started[0]
                    assert 13 < gap < 21
                    print(json.dumps({"stalled_read_recovery_s": round(gap, 2)}))
        finally:
            server.should_exit = True
            await runner
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())

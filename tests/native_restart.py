"""Native restart / soak pilot. Launch exclusively via native_restart.sh."""

import asyncio
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import psutil
import uvicorn

from worker import center, ipc
from worker.policy import require

from .desktop_history import Session
from .desktop_soak import resources, usage
from .test_lab_registry import seed
from .test_system import fixture

HERE = Path(__file__).parent
LAB = "/api/lab/demo"
FRONT = Path("/tmp/fixture-ui")


def sample(pid):
    try:
        root = psutil.Process(pid)
        children = root.children(recursive=True)
        names = {p.name() for p in children}
        if not all(
            any(n.startswith(prefix) for n in names)
            for prefix in ("WebKitWeb", "WebKitNetwork")
        ):
            return None
        gui = usage([root, *children])
        daemon = usage([psutil.Process()])
        if gui and daemon and set(children) == set(root.children(recursive=True)):
            return time.monotonic(), gui, daemon
    except psutil.NoSuchProcess:
        pass
    return None


class Pilot:
    def __init__(self, e, seconds, idle):
        self.engine = e
        self.seconds = seconds
        self.idle = idle
        self.queue = asyncio.Queue()
        self.step = asyncio.Event()
        self.proceed = asyncio.Event()
        self.release = asyncio.Event()
        self.posts = self.acks = self.history = self.cursors = 0
        self.sessions = set()
        self.held = None
        shutil.copytree("/dist", FRONT)
        self.index = (FRONT / "index.html").read_text()
        assets = FRONT / "assets"
        shutil.copyfile(HERE / "native_restart.js", assets / "native_restart.js")
        script = (
            (HERE / "desktop_history.js")
            .read_text()
            .replace("pc.workspace.v1.web", "pc.workspace.v1.main")
        )
        (assets / "desktop_history.js").write_text(script)

    def verify_run(self, unread):
        rows = self.engine.db.execute("SELECT id,status FROM lab_runs").fetchall()
        pending = self.engine.db.execute("SELECT run FROM lab_unread_starts").fetchall()
        require(len(rows) == 1 and rows[0][1] == "QUEUED", "expected one paused job")
        require(
            [r[0] for r in pending] == ([rows[0][0]] if unread else []),
            "unexpected receipt",
        )
        return rows[0][0]

    async def record(self, r, call_next):
        path = r.url.path
        response = await call_next(r)
        if response.status_code == 200 and path in ("/api/session", "/api/monitor"):
            self.sessions.add(path)
        if r.method == "POST" and path == LAB:
            self.posts += 1
            if response.status_code != 200 or self.posts != 1:
                self.queue.put_nowait(
                    (
                        f"unexpected start {response.status_code} {self.posts} {response.headers.get('X-Training-Admission')}",
                        None,
                    )
                )
            else:
                self.held = asyncio.Event()
                self.queue.put_nowait(("committed", None))
                try:
                    await asyncio.wait_for(self.release.wait(), 20)
                finally:
                    self.held.set()
        if path == LAB + "/training-receipts" and r.method == "POST":
            self.acks += 1
        if path.endswith("/experience") and path.startswith("/api/lab/"):
            self.history += 1
            self.cursors += int("cursor" in r.query_params)
            if response.status_code != 200:
                self.queue.put_nowait(("history error", None))
        if (
            path == "/assets/native_restart.js"
            and r.method == "HEAD"
            and response.status_code == 200
        ):
            # Synchronize the JS clock with the sampler at both interval boundaries.
            self.proceed.clear()
            self.step.set()
            self.queue.put_nowait(
                (r.headers.get("x-test-step"), r.headers.get("x-test-run"))
            )
            await asyncio.wait_for(self.proceed.wait(), 5)
        return response

    async def expect(self, label):
        event, run = await asyncio.wait_for(self.queue.get(), 30)
        require(event == label, f"expected {label}, got {event}")
        self.step.clear()
        self.proceed.set()
        return run

    async def launch(self, phase):
        self.sessions.clear()
        script = (
            '<script src="/assets/desktop_history.js"></script>'
            f'<script src="/assets/native_restart.js" data-phase="{phase}" '
            f'data-seconds="{self.seconds}" data-idle="{self.idle}"></script>'
        )
        (FRONT / "index.html").write_text(
            self.index.replace("</head>", script + "</head>")
        )
        return await asyncio.create_subprocess_exec(
            "/client",
            start_new_session=True,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def window(self, pid, label, seconds):
        await self.expect(label)
        before = self.cursors
        start = time.monotonic()
        samples = []
        while True:
            point = sample(pid)
            if point:
                samples.append(point)
            if time.monotonic() - start > seconds + 25:
                raise TimeoutError(label)
            if not self.queue.empty():
                break
            try:
                await asyncio.wait_for(self.step.wait(), 0.5)
            except TimeoutError:
                continue
            break
        require(
            time.monotonic() - start >= seconds - 0.1
            and len(samples) >= max(2, seconds),
            "short window or missing WebKit process samples",
        )
        count = self.cursors - before
        require((count > 0) == (label == "active"), "unexpected history activity")
        print(
            json.dumps(
                {
                    "window": label,
                    "seconds": round(time.monotonic() - start, 2),
                    "cycles": count,
                    "gui": resources([(t, g) for t, g, _ in samples]),
                    "server": resources([(t, s) for t, _, s in samples]),
                }
            ),
            flush=True,
        )

    async def execute(self):
        first = await self.launch("start")
        try:
            await self.expect("committed")
            run = self.verify_run(True)
            require(
                len(self.sessions) == 2 and not self.held.is_set(),
                "missing session or response already sent",
            )
        finally:
            await stop(first)
            self.release.set()
        await asyncio.wait_for(self.held.wait(), 5)
        require(
            first.returncode == -signal.SIGKILL
            and self.acks == 0
            and self.verify_run(True) == run,
            "first client acknowledged or exited early",
        )
        print(
            "First native process group stopped after commit, receipt unread",
            flush=True,
        )
        Session(self.engine)
        # Put the two sets of fixture markers after the initial launch events.
        with self.engine.transaction():
            self.engine.db.execute(
                "UPDATE lab_history SET at=? WHERE kind='model'", (time.time(),)
            )
        other = await self.launch("recover")
        try:
            require(
                first.pid != other.pid and await self.expect("recovered") == run,
                "different job",
            )
            require(len(self.sessions) == 2, "missing second native session")
            for _ in range(3):
                await self.window(other.pid, "idle", self.idle)
                await self.window(other.pid, "active", self.seconds)
            await self.window(other.pid, "idle", self.idle)
            await self.expect("done")
            require(other.returncode is None, "second process stopped")
            require(
                self.verify_run(False) == run and self.posts == self.acks == 1,
                "unexpected replay",
            )
            require(
                self.history == 3 * self.cursors and self.queue.empty(),
                "history request mismatch",
            )
            print(
                "Native restart verified, one queued job, one receipt acknowledged, cycles",
                self.cursors,
            )
        finally:
            await stop(other)


async def stop(proc):
    if proc.returncode is None:
        require(os.getpgid(proc.pid) == proc.pid, "client not isolated")
        os.killpg(proc.pid, signal.SIGKILL)
    await asyncio.wait_for(proc.wait(), 5)
    # Private PID namespace. Also catch WebKit helpers in a separate process group.
    async with asyncio.timeout(5):
        while live_client(proc.pid):
            await asyncio.sleep(0.05)


def live_client(group):
    for proc in psutil.process_iter(["status", "name"]):
        try:
            if proc.info["status"] != psutil.STATUS_ZOMBIE and (
                os.getpgid(proc.pid) == group or proc.info["name"].startswith("WebKit")
            ):
                return True
        except ProcessLookupError:
            continue
    return False


async def main():
    seconds, idle = map(int, sys.argv[1:])
    require(2 <= min(seconds, idle) <= max(seconds, idle) <= 1800, "invalid durations")
    runtime = Path("/run/user") / str(os.getuid())
    require(
        os.environ.get("TEST_ISOLATION") == "1"
        and os.environ.get("PANOPTICAT_DESKTOP_ONLY") == "1"
        and Path.home() == Path("/home/test")
        and Path("/client").is_file()
        and (runtime / "bus").is_socket()
        and Path("/proc/1").stat().st_uid == os.getuid(),
        "run via native_restart.sh",
    )
    tmp = Path("/tmp/fixture")
    tmp.mkdir()
    engine = fixture(tmp)
    engine.daemon = False
    seed(engine)
    for provider in engine.providers.adapters:
        engine.providers.save("provider/" + provider, enabled=False)
    pilot = Pilot(engine, seconds, idle)
    app = center.app_for(engine, FRONT)
    app.middleware("http")(pilot.record)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=8765,
            log_level="error",
            access_log=False,
            timeout_graceful_shutdown=3,
        )
    )
    runner = asyncio.create_task(server.serve())
    try:
        while not server.started and not runner.done():
            await asyncio.sleep(0.05)
        require(server.started, "server failed")
        addr = runtime / "panopticat.sock"
        require(not os.path.lexists(addr), "socket already exists")
        async with await ipc.listen(engine, addr, reload=False):
            await pilot.execute()
    finally:
        server.should_exit = True
        await runner
        await engine.close()
        engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

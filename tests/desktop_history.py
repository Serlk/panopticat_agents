"""Two disposable projects, real Lab reads and an intentionally delayed first response."""

import asyncio
import shutil
import time

from worker import lab_registry
from worker.policy import require

from .desktop_soak import resources, sample, summary


class Session:
    def __init__(self, e):
        other = e.cwd.parent / "second"
        shutil.copytree(e.cwd, other)
        e.cfg.allowed_projects["second"] = e.cfg.allowed_projects["demo"].model_copy(
            update={"path": str(other)}
        )
        e.register(other, "second")
        for pid in ("demo", "second"):
            scope = lab_registry.scope(e, pid)
            with e.transaction():
                e.db.executemany(
                    """INSERT INTO lab_history(scope,kind,id,version,status,digest,at)
                    VALUES(?,'model',?,1,'CANDIDATE',?,?)""",
                    (
                        (scope, f"{pid}-sample-{i:03d}", "f" * 64, i + 1)
                        for i in range(80)
                    ),
                )
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.returned = asyncio.Event()
        self.requests = self.cursors = self.errors = 0

    async def record(self, request, response):
        if request.url.path not in (
            "/api/lab/demo/experience",
            "/api/lab/second/experience",
        ):
            return
        self.requests += 1
        self.cursors += int("cursor" in request.query_params)
        self.errors += int(response.status_code != 200)
        if self.requests == 1:
            require(
                request.url.path == "/api/lab/demo/experience" and not self.errors,
                "expected project A",
            )
            self.held.set()
            await asyncio.wait_for(self.release.wait(), 12)
            self.returned.set()

    async def exercise(self, e, proc, rounds):
        async def send(action):
            proc.stdin.write((action + "\n").encode())
            await proc.stdin.drain()

        async def expect(*states):
            row = (await asyncio.wait_for(proc.stdout.readline(), 12)).strip().decode()
            require(
                row in states,
                "unexpected WebView history state "
                + (
                    row
                    if row in ("older", "latest", "ready", "mixed", "missing", "failed")
                    else "unknown"
                ),
            )
            return row

        await expect("ready")
        await send("show")
        await asyncio.wait_for(self.held.wait(), 12)
        await send("switch")
        await expect("ready")
        await send("show")
        await expect("latest")
        self.release.set()
        await asyncio.wait_for(self.returned.wait(), 5)
        await asyncio.sleep(0.2)
        require(
            not getattr(e, "experience_readers", 0),
            "busy reader after delayed response",
        )
        # Remount even when project and page are identical. Neither
        # duplication nor closing the copy should reopen a cursor.
        await send("older")
        await expect("older")
        await send("duplicate")
        await expect("ready")
        await send("show")
        await expect("latest")
        await send("return")
        await expect("ready")
        require((self.requests, self.cursors) == (4, 1), "unexpected tab replay")

        opened, switched, samples = [], [], []
        stale = 0
        start = time.monotonic()
        for i in range(rounds):
            now = time.monotonic()
            await send("switch")
            await expect("ready")
            switched.append(1000 * (time.monotonic() - now))
            now = time.monotonic()
            await send("show")
            await expect("latest")
            opened.append(1000 * (time.monotonic() - now))
            await send("older")
            await expect("older")
            await send("close")
            await expect("ready")
            await send("show")
            stale += int(await expect("latest", "older") == "older")
            await send("close")
            await expect("ready")
            if i % max(1, rounds // 100) == 0:
                value = await asyncio.to_thread(sample, proc.pid)
                if value:
                    samples.append(value)
        duration = time.monotonic() - start
        require(len(samples) >= min(10, rounds) * 0.8, "incomplete process samples")
        await asyncio.sleep(2)
        idle = await asyncio.to_thread(sample, proc.pid)
        await send("finish")
        await expect("ready")
        require(
            not self.errors and not getattr(e, "experience_readers", 0),
            "unexpected response or busy reader",
        )
        require(self.requests == rounds * 3 + 4, "unexpected history request count")
        report = {
            "cycles": rounds,
            "duration_s": round(duration, 2),
            "stale_reopens": stale,
            "history_reads": self.requests,
            "cursor_reads": self.cursors,
            "switch_ms": summary(switched),
            "open_ms": summary(opened),
        }
        for index, name in ((1, "server"), (2, "webview")):
            report[name] = resources([(row[0], row[index]) for row in samples])
            report[name]["idle_pss_mib"] = (
                round(idle[index]["pss"] / 2**20, 2)
                if idle and idle[index]["pss"] is not None
                else None
            )
        return report

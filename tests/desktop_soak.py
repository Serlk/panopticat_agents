"""Opt-in local WebKitGTK endurance run, invoked by tests.desktop_browser."""

import asyncio
import itertools
import statistics
import time
from unittest.mock import patch

import psutil

from worker import atlas, lab_jobs
from worker.policy import require

from .atlas_soak import PROJECTS, prepare, snapshot, summary
from .monitor_load_pilot import seed
from .monitor_workers_pilot import save_batch
from .test_lab_jobs import queued

HISTORY = 1000
FILES = 256
KEYS = [f"{i:032x}" for i in (101, 501, 999)]


def setup(e):
    prepare(e, FILES)
    e.daemon = False
    e.cfg.local_order = False
    e.cfg.agent_rag = True
    seed(e, HISTORY)
    run_id, _ = queued(e, epochs=12)
    e.daemon = True
    return run_id


def usage(processes):
    rss = pss = 0
    cpu = {}
    for p in processes:
        try:
            stats = p.cpu_times()
            cpu[(p.pid, p.create_time())] = stats.user + stats.system
            rss += p.memory_info().rss
            if pss is not None:
                try:
                    pss += p.memory_full_info().pss
                except (psutil.AccessDenied, AttributeError):
                    pss = None
        except psutil.NoSuchProcess:
            return None
    return {"rss": rss, "pss": pss, "cpu": cpu}


def sample(pid):
    # A short-lived helper can disappear between enumeration and name().
    # Discard the whole sample rather than undercounting memory.
    try:
        children = [(p, p.name()) for p in psutil.Process(pid).children(recursive=True)]
        views = [p for p, name in children if name != "Xvfb"]
        require(
            any(name.startswith("WebKitWeb") for _, name in children), "missing WebView"
        )
        now = time.monotonic()
        server, gui = usage([psutil.Process()]), usage(views)
        return (now, server, gui) if server and gui else None
    except psutil.NoSuchProcess:
        return None


def resources(series):
    """Report CPU relative to a single core. Never impute inaccessible PSS."""
    cpu = []
    for (a, old), (b, new) in itertools.pairwise(series):
        shared = old["cpu"].keys() & new["cpu"].keys()
        if shared and b > a:
            cpu.append(
                100 * sum(new["cpu"][p] - old["cpu"][p] for p in shared) / (b - a)
            )
    report = {
        "samples": len(series),
        "max_processes": max(len(s["cpu"]) for _, s in series),
        "cpu_percent": summary(cpu) if cpu else None,
    }
    for key in ("rss", "pss"):
        values = [s[key] for _, s in series]
        if None in values:
            report[key + "_mib"] = None
            continue
        mb = [x / 2**20 for x in values]
        # Compare disjoint windows after initial allocations rather than fitting
        # a leak from a cold start. A positive delta is not a leak verdict.
        fifths = (
            [
                statistics.median(mb[len(mb) * i // 5 : len(mb) * (i + 1) // 5])
                for i in range(5)
            ]
            if len(mb) >= 5
            else []
        )
        report[key + "_mib"] = summary(mb) | {
            "median_by_fifth": [round(x, 2) for x in fifths],
            "last_minus_second_fifth": round(fifths[4] - fifths[1], 2)
            if fifths
            else None,
        }
    return report


async def work(e, run_id, spans, admitted):
    epoch = lab_jobs.epoch

    async def timed_epoch(*args):
        start = time.monotonic()
        admitted.set()
        result = await epoch(*args)
        spans["epoch"].append((start, time.monotonic()))
        return result

    async def training():
        start = time.monotonic()
        with patch.object(lab_jobs, "epoch", new=timed_epoch):
            await e.schedule(run_id)
        spans["job"].append((start, time.monotonic()))
        row = lab_jobs.get(e, run_id)
        require(row["status"] == "COMPLETED" and row["history"], "training incomplete")
        return row["epoch"]

    async def indexing():
        await admitted.wait()
        for _ in range(10):
            count = 0
            for pid in PROJECTS:
                start = time.monotonic()
                count += await atlas.refresh(e, pid)
                spans["index"].append((start, time.monotonic()))
            if not count:
                break
        counts = snapshot(e)
        require(
            all(
                v["files"] >= FILES and not v["pending"] and not v["vectors"]
                for v in counts.values()
            ),
            "incomplete text indexing",
        )
        return sum(v["files"] for v in counts.values())

    async with asyncio.TaskGroup() as group:
        epochs = group.create_task(training())
        files = group.create_task(indexing())
    return {"epochs": epochs.result(), "indexed_files": files.result()}


def overlapping(windows, spans):
    return [
        ms for sent, seen, ms in windows if any(sent < b and seen > a for a, b in spans)
    ]


async def exercise(e, proc, rounds, run_id):
    async def expect(index):
        value = await asyncio.wait_for(proc.stdout.readline(), 12)
        require(value.strip() == str(index).encode(), "unexpected WebKitGTK card")

    await expect(0)
    started = time.monotonic()
    windows = []
    samples = []
    spans = {"job": [], "index": [], "epoch": []}
    admitted = asyncio.Event()
    previous = 0
    async with asyncio.TaskGroup() as group:
        # Do not consume any admission slots with synthetic worker records
        # until the real training job has obtained its lease.
        mixed = group.create_task(work(e, run_id, spans, admitted))
        await asyncio.wait_for(admitted.wait(), 12)
        for i in range(rounds):
            sent = time.monotonic()
            save_batch(e, i, KEYS, title=f"Timing {i}")
            event = e.events(latest=True, limit=1)[0]
            require(
                event["event_id"] > previous
                and event["task_id"] == KEYS[-1]
                and event["event_type"] == "TASK_PROGRESS",
                "missing progress",
            )
            previous = event["event_id"]
            await expect(i + 1)
            shown = time.monotonic()
            windows.append((sent, shown, 1000 * (shown - sent)))
            if i != rounds - 1:
                result = await asyncio.to_thread(sample, proc.pid)
                if result is not None:
                    samples.append(result)
                await asyncio.sleep(max(0, 1 - (time.monotonic() - sent)))
    require(len(samples) >= rounds * 0.8, "incomplete process samples")
    require(
        len(e.all()) == HISTORY
        and not e.db.execute("SELECT 1 FROM lab_leases").fetchone(),
        "unexpected final ledger",
    )
    report = {
        "duration_s": round(time.monotonic() - started, 2),
        "history": HISTORY,
        "updated_workers": len(KEYS),
        "write_to_visible_ms": summary([w[2] for w in windows]),
        **mixed.result(),
    }
    require(len(spans["epoch"]) == report["epochs"], "lost epoch timing")
    spans["mixed"] = [
        (max(a, c), min(b, d))
        for a, b in spans["epoch"]
        for c, d in spans["index"]
        if max(a, c) < min(b, d)
    ]
    for key, periods in spans.items():
        subset = overlapping(windows, periods)
        report[key + "_overlap_ms"] = summary(subset) if subset else None
    require(report["mixed_overlap_ms"], "no visible update during concurrent work")
    for i, name in enumerate(("server", "webview"), 1):
        report[name] = resources([(r[0], r[i]) for r in samples])
    return report

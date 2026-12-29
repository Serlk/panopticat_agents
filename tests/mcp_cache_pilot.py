"""Opt-in synthetic MCP replay. Run with tests/mcp_cache_pilot.sh, never on a user repo."""

import argparse
import asyncio
import contextvars
import errno
import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from collections.abc import MutableMapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from mcp.shared.memory import create_connected_server_and_client_session as connect

from worker import (
    atlas,
    briefing,
    lab_workloads,
    local_order,
    memory,
    policy,
    query_stats,
    server,
    trees,
)
from worker import embedding_profiles as ep
from worker.store import Store

from .test_atlas import setup
from .test_context_delta import chat
from .test_file_view import commit
from .test_system import fixture

PID = "demo"
NORMALIZER = "NFC-v1"
BATCH = 10
CURRENT = contextvars.ContextVar("replay")
LIMIT = 2_000_000_000


class PilotError(RuntimeError):
    """Only fixed reason strings can reach the aggregate report."""


def failure(exc):
    if isinstance(exc, BaseExceptionGroup):
        return failure(exc.exceptions[0])
    if isinstance(exc, PilotError):
        return str(exc)
    if isinstance(exc, lab_workloads.Busy):
        return "device busy"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    return "runtime failure"


def check(ok, reason):
    if not ok:
        raise PilotError(reason)


git = trees.git


def dated_git(root, *args, **kwargs):
    if "commit" in args:
        stamp = "2026-01-01T00:00:00+00:00"
        kwargs["env"] = {"GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp}
    return git(root, *args, **kwargs)


def corpus(root):
    cases = []
    terms = [
        ("valve", "клапан"),
        ("turbine", "турбина"),
        ("battery", "аккумулятор"),
        ("bridge", "мост"),
        ("wheel", "колесо"),
        ("clutch", "сцепление"),
        ("brake", "тормоз"),
        ("rudder", "руль"),
        ("filter", "фильтр"),
        ("gear", "шестерня"),
        ("engine", "двигатель"),
        ("pump", "насос"),
        ("throttle", "дроссель"),
        ("gauge", "манометр"),
        ("piston", "поршень"),
    ]
    absent = [
        "рецепт",
        "облако",
        "лимон",
        "магнит",
        "шахматы",
        "шахта",
        "клавиатура",
        "коралл",
        "театр",
        "пицца",
        "школа",
        "почта",
        "футбол",
        "молоко",
        "бинокль",
    ]
    for (name, ru), unknown in zip(terms, absent, strict=True):
        path = f"{name}.py"
        (root / path).write_text(
            f'def inspect_{name}():\n    """{ru} indicator for {name} maintenance"""\n    return 17\n'
        )
        cases.extend(
            [
                (f"inspect_{name}", path),
                (f"{name} maintenance", path),
                (f"где {ru}", path),
                (unknown, None),
            ]
        )
    commit(root)
    return cases


class ScopedCache(MutableMapping):
    """Only vectors and opaque keys. Native caller still owns TTL, order and capacity."""

    def __init__(self, enabled):
        self.tables = {}
        self.secret = secrets.token_bytes(32)
        self.enabled = enabled

    def opaque(self, stamp):
        if isinstance(stamp, bytes):  # native TTL sweep over stored keys
            return stamp
        scope, query = CURRENT.get()
        return hmac.digest(
            self.secret,
            repr(
                (scope, NORMALIZER, unicodedata.normalize("NFC", query), stamp)
            ).encode(),
            "sha256",
        )

    def table(self):
        # The native FIFO inspects length, iterates, and pops opaque keys.
        # All three operations need the same boundary as lookup.
        scope, _ = CURRENT.get()
        owner = hmac.digest(self.secret, repr(scope[:2]).encode(), "sha256")
        if owner not in self.tables:
            # One namespace in the experiment. Allow bounded isolation tests
            # without silently evicting any other principal's measurements.
            check(len(self.tables) < 4, "namespace limit")
            self.tables[owner] = {}
        return self.tables[owner]

    def __len__(self):
        if CURRENT.get(None) is None:
            # The operator checks for an empty cache outside request scope.
            return sum(map(len, self.tables.values()))
        return len(self.table())

    def __iter__(self):
        return iter(self.table())

    def __getitem__(self, stamp):
        return self.table()[self.opaque(stamp)]

    def __setitem__(self, stamp, item):
        if self.enabled:
            self.table()[self.opaque(stamp)] = item

    def __delitem__(self, stamp):
        del self.table()[self.opaque(stamp)]

    def clear(self):
        if CURRENT.get(None) is None:
            self.tables.clear()
        else:
            self.table().clear()


def binding(e, pid, *, checked_revision=None):
    pin, _, git, _ = memory.scope(e, pid, True)
    rev = checked_revision or memory.head(git)
    check(atlas.fresh(e, pid, pin, rev) and ep.compatible(e), "stale index")
    return (
        os.getuid(),
        pid,
        pin,
        rev,
        atlas.epoch(e, pid),
        atlas.VERSION,
        ep.MODEL,
        ep.REVISION,
        ep.SPACE,
    )


def snapshot(e, rev):
    sources = {}
    for entry in trees.git(e.cwd, "ls-tree", "-rz", rev).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.split()
        check((mode, kind) == (b"100644", b"blob"), "invalid source")
        data = trees.git(e.cwd, "cat-file", "blob", oid.decode())
        sources[path.decode()] = (oid.decode(), data.splitlines(keepends=True))
    return sources


def verify(e, result, scope, sources, *, checked_revision=None):
    """Fail closed before retaining even a digest for comparison."""
    check(
        result["project"] == PID
        and result["revision"] == scope[3]
        and binding(e, PID, checked_revision=checked_revision) == scope,
        "revision or access changed",
    )
    matches = result["untrusted_matches"]
    check(len(matches) <= 5, "excess references")
    quotes = []
    for r in matches:
        path = r["path"]
        check(path in sources, "unknown source")
        oid, lines = sources[path]
        a, b = r["line"], r["end_line"]
        check(1 <= a <= b <= len(lines), "invalid citation")
        row = e.db.execute(
            """SELECT 1 FROM rag_files f JOIN rag_units u USING(project,path)
        WHERE project=? AND path=? AND oid=? AND state='ready' AND u.line=? AND u.last=? AND u.symbol=? AND u.kind=?""",
            (PID, path, oid, a, b, r.get("symbol", ""), r["kind"]),
        ).fetchone()
        check(row, "invalid source revision")
        quotes.append((oid, hashlib.sha256(b"".join(lines[a - 1 : b])).hexdigest()))
    ctx = result["context"]
    check(
        ctx["receipt_status"] == "new" and ctx["coverage"]["pending_files"] == 0,
        "partial index or receipt",
    )
    return ep.digest(
        [
            matches,
            quotes,
            result["limited"],
            ctx["receipt_status"],
            ctx["coverage"],
            result.get("answer"),
        ]
    )


@dataclass
class Sample:
    digest: str
    mode: str
    stage: float
    full: float
    empty: bool
    gold: bool | None


def summary(rows):
    out = {
        "n": len(rows),
        "modes": dict(Counter(r.mode for r in rows)),
        "empty": sum(r.empty for r in rows),
        "relevant_at_5": sum(r.gold is True for r in rows),
        "negative_with_hits": sum(r.gold is None and not r.empty for r in rows),
    }
    for name in ("stage", "full"):
        v = sorted(getattr(r, name) for r in rows)
        out[name + "_ms"] = {
            "median": round(statistics.median(v), 4),
            "p95": round(v[(95 * len(v) - 1) // 100], 4),
        }
    return out


def passes(cold, warm):
    c, w = cold["full_ms"], warm["full_ms"]
    return bool(
        not cold.get("busy")
        and not warm.get("busy")
        and warm["modes"].get("CACHE")
        and c["median"] > 0
        and Decimal(str(w["median"])) * 10 <= Decimal(str(c["median"])) * 9
        and w["p95"] <= c["p95"]
    )


def guardrails():
    check(os.environ.get("TEST_ISOLATION") == "1", "isolation required")
    for af in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(af):
                raise RuntimeError("network enabled")
        except OSError as exc:
            check(exc.errno in {errno.EAFNOSUPPORT, errno.EPERM}, "network guard")
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[
        1
    ].strip().lstrip("/")
    check(
        int((cg / "memory.max").read_text()) <= LIMIT - ep.LIMIT
        and int((cg / "memory.swap.max").read_text()) == 0,
        "memory guard",
    )
    return cg


class Replay:
    def __init__(self, e, store, *, width=BATCH):
        self.e = e
        self.store = store
        self.width = width
        self.peak = self.busy = self.packets = self.wait_ms = 0
        self.lease = lab_workloads.accelerated
        self.exchange = local_order.exchange
        self.lookup = briefing.lookup
        self.record = briefing.record
        self.submit = memory.leased_embed

    async def scheduled(self, _, operation, rows):
        check(self.store is not None, "unexpected NPU")
        # No retry of an encoder operation, only of an unacquired lease.
        sent = False

        async def once(payload):
            nonlocal sent
            sent = True
            return await operation(payload)

        for attempt in range(13):
            try:
                return await self.lease(self.store, once, rows)
            except lab_workloads.Busy:
                if sent:
                    raise
                self.busy += 1
                if attempt == 12:
                    raise
                start = time.monotonic()
                await asyncio.sleep(0.75)
                self.wait_ms += 1000 * (time.monotonic() - start)
                if hasattr(self, "scope"):
                    check(
                        binding(self.e, PID) == self.scope,
                        "revision changed while waiting",
                    )

    async def measured(self, rows):
        result = await self.exchange(rows)
        self.peak = max(self.peak, result["peak"])
        self.packets += 1
        return result

    def recorded(self, e, pid, surface, mode, started, hits, **extra):
        elapsed = (time.monotonic() - started) * 1000
        self.times[CURRENT.get()[1]] = elapsed
        return self.record(e, pid, surface, mode, started, hits, **extra)

    async def stage(self, e, pid, query, *args, **kw):
        check(e is self.e and pid == PID and query in self.waiting, "wrong scope")
        token = CURRENT.set((self.scope, query))
        try:
            # lookup runs atlas.validate (including asynchronous HEAD) just before
            # returning. Validate the matching blob/range before MCP serialization.
            result = await self.lookup(e, pid, query, *args, **kw)
            self.digests[query] = verify(
                e, result, self.scope, self.sources, checked_revision=result["revision"]
            )
            return result
        finally:
            self.arrive(query)
            CURRENT.reset(token)

    def arrive(self, q):
        self.waiting.discard(q)
        if not self.waiting:
            self.ready.set()

    async def batch(self, e, inputs, **kwargs):
        # Only the synthetic, single-snapshot workload opts into queue coalescing.
        if kwargs.get("priority") != 0 or self.width == 1:
            return await self.submit(e, inputs, **kwargs)
        scope, q = CURRENT.get()
        check(
            scope == self.scope and kwargs.get("guard") and len(inputs) == 1,
            "invalid dispatch",
        )
        self.arrive(q)
        await self.ready.wait()
        return await self.submit(e, inputs, scope=scope, **kwargs)

    async def call(self, q, gold):
        args = {
            "query": q,
            "action": "context",
            "semantic": True,
            "limit": 5,
            "context_options": {"chat_ref": self.chat, "level": "standard"},
        }
        start = time.perf_counter()
        reply = await self.client.call_tool("memory_search", args)
        elapsed = (time.perf_counter() - start) * 1000
        check(not reply.isError and reply.structuredContent, "MCP error")
        result = reply.structuredContent
        digest = verify(
            self.e,
            result,
            self.scope,
            self.sources,
            checked_revision=result["revision"],
        )
        check(digest == self.digests.pop(q), "wire mismatch")
        refs = result["untrusted_matches"]
        check(
            result["mode"] in ({"CACHE", "NPU"} if self.store else {"TEXT"}),
            "backend changed",
        )
        return Sample(
            digest,
            result["mode"],
            self.times.pop(q),
            elapsed,
            not refs,
            None if gold is None else any(r["path"] == gold for r in refs),
        )

    async def block(self, cases, control=None):
        out = []
        previous = (self.busy, self.wait_ms, self.packets)
        for start in range(0, len(cases), self.width):
            check(binding(self.e, PID) == self.scope, "stale batch")
            group = cases[start : start + self.width]
            self.digests = {}
            self.waiting = {q for q, _ in group}
            self.times = {}
            self.ready = asyncio.Event()
            async with asyncio.TaskGroup() as tg:
                jobs = [tg.create_task(self.call(q, gold)) for q, gold in group]
            rows = [j.result() for j in jobs]
            check(binding(self.e, PID) == self.scope, "stale batch")
            if control is not None:
                check(
                    [r.digest for r in rows]
                    == [r.digest for r in control[start : start + len(group)]],
                    "parity",
                )
            out.extend(rows)
        self.counts = {
            "busy": self.busy - previous[0],
            "lease_wait_ms": round(self.wait_ms - previous[1], 2),
            "npu_packets": self.packets - previous[2],
        }
        return out

    async def experiment(self, cases, report, control_only):
        e = self.e
        e.rag_pairs = ScopedCache(False)
        control = await self.block(cases)
        report["control"] = summary(control) | self.counts
        check(
            not e.rag_pairs and "CACHE" not in report["control"]["modes"],
            "control contaminated",
        )
        # Parity alone would accept a broken baseline, even an empty one.
        # Reject it before warming or timing anything, including control-only runs.
        baseline = report["control"]
        check(
            baseline["n"] == 60
            and baseline["relevant_at_5"] == 45
            and baseline["negative_with_hits"] == 0
            and baseline["empty"] == 15
            and sum(row.gold is None for row in control) == 15,
            "control quality",
        )
        print("control verified", file=sys.stderr, flush=True)
        if control_only:
            return
        e.rag_pairs = ScopedCache(True)
        await self.block(cases[:BATCH], control)
        report["short_repeat"] = (
            summary(await self.block(cases[:BATCH], control)) | self.counts
        )
        if self.store:
            check(report["short_repeat"]["modes"] == {"CACHE": BATCH}, "cache probe")
        for i in range(5):
            pair = {}
            for mode in ("warm", "cold") if i % 2 else ("cold", "warm"):
                e.rag_pairs = ScopedCache(True)
                if mode == "warm":
                    pair["prime"] = (
                        summary(await self.block(cases, control)) | self.counts
                    )
                pair[mode] = summary(await self.block(cases, control)) | self.counts
            pair["first"] = "warm" if i % 2 else "cold"
            pair["threshold"] = passes(pair["cold"], pair["warm"])
            report["pairs"].append(pair)
            print("pair", i + 1, "verified", file=sys.stderr, flush=True)
        report["qualifying_pairs"] = sum(p["threshold"] for p in report["pairs"])
        report["independent_review_candidate"] = (
            self.width == 1 and report["qualifying_pairs"] >= 4
        )

    async def paired_clients(self, cases, report):
        """Two separate MCP requests. No synthetic queue grouping or cache patch."""
        e = self.e
        other = chat(e, "second-session", "second-turn")
        report.update(
            queue="native", concurrency=2, transport="FastMCP / context standard"
        )
        for idx in range(3):
            query, gold = cases[idx]
            expected = None
            pair = {}

            async def read(ref, q=query):
                start = time.perf_counter()
                response = await self.client.call_tool(
                    "memory_search",
                    {
                        "query": q,
                        "action": "context",
                        "semantic": True,
                        "limit": 5,
                        "context_options": {"chat_ref": ref, "level": "standard"},
                    },
                )
                ms = round(1000 * (time.perf_counter() - start), 3)
                check(not response.isError and response.structuredContent, "MCP error")
                return response.structuredContent, ms

            for mode in ("measure", "share") if idx % 2 == 0 else ("share", "measure"):
                e.cfg.mcp_embedding_policy = mode
                initial_size = len(getattr(e, "rag_pairs", {}))
                first = self.packets
                busy = self.busy
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(read(ref)) for ref in (self.chat, other)]
                results, latencies = zip(*(t.result() for t in tasks), strict=True)
                modes = sorted(r["mode"] for r in results)
                check(
                    modes == ["NPU", "SHARED" if mode == "share" else "NPU"],
                    "inconsistent modes",
                )
                check(
                    len({r["context"]["receipt"] for r in results}) == 2,
                    "shared receipt",
                )
                check(
                    self.packets - first == (1 if mode == "share" else 2),
                    "packet count",
                )
                check(len(e.rag_pairs) == initial_size + 1, "cache insertion")
                cached, hit_ms = await read(other)
                check(
                    cached["mode"] == "CACHE"
                    and self.packets - first == modes.count("NPU"),
                    "cache miss",
                )
                for result in (*results, cached):
                    value = verify(e, result, self.scope, self.sources)
                    if expected is None:
                        expected = value
                    check(
                        expected == value
                        and any(r["path"] == gold for r in result["untrusted_matches"]),
                        "parity",
                    )
                pair[mode] = {
                    "npu_packets": self.packets - first,
                    "modes": modes,
                    "full_ms": sorted(latencies),
                    "cache_ms": hit_ms,
                    "busy": self.busy - busy,
                }
            report["pairs"].append(pair)
            print("sharing pair", idx + 1, "verified", file=sys.stderr, flush=True)

    async def run(self, report, control_only, *, sharing=False):
        e = self.e
        setup(e)
        with patch.object(trees, "git", new=dated_git):
            cases = corpus(e.cwd)
        self.chat = chat(e)
        e.monitor = asyncio.Event().wait
        with (
            patch.object(
                local_order,
                "present",
                new=local_order.present if self.store else lambda: False,
            ),
            patch.object(query_stats, "record", new=lambda *a, **kw: None),
            patch.object(local_order, "exchange", new=self.measured),
            patch.object(lab_workloads, "accelerated", new=self.scheduled),
            patch.object(
                memory, "leased_embed", new=self.submit if sharing else self.batch
            ),
            patch.object(
                briefing, "record", new=self.record if sharing else self.recorded
            ),
            patch.object(
                briefing, "lookup", new=self.lookup if sharing else self.stage
            ),
        ):
            async with connect(server.build(e)) as client:
                self.client = client
                while await atlas.refresh(e, PID):
                    pass
                if self.store:
                    while await atlas.fill(e, PID):
                        pass
                    check(
                        not e.db.execute(
                            "SELECT 1 FROM rag_units WHERE vector IS NULL OR length(vector)!=1024"
                        ).fetchone(),
                        "index incomplete",
                    )
                self.scope = binding(e, PID)
                self.sources = snapshot(e, self.scope[3])
                report.update(
                    corpus=ep.digest(
                        [cases, sorted((k, v[0]) for k, v in self.sources.items())]
                    ),
                    revision=self.scope[3],
                    index=atlas.VERSION,
                    epoch=self.scope[4],
                )
                if getattr(self, "expected", None):
                    check(
                        all(report.get(k) == v for k, v in self.expected.items()),
                        "registered corpus changed",
                    )
                if sharing:
                    await self.paired_clients(cases, report)
                else:
                    await self.experiment(cases, report, control_only)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", action="store_true")
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--sharing", action="store_true")
    parser.add_argument("--registered", nargs=2, metavar=("TASK", "RECEIPT"))
    args = parser.parse_args()
    if args.sharing and (not args.local_npu or args.serial or args.control_only):
        parser.error("sharing requires --local-npu alone")
    logging.disable(logging.CRITICAL)
    cg = guardrails()
    if args.registered:
        from .registered_pilot import registered

        if args.control_only or args.sharing or args.serial:
            parser.error("incompatible registered mode")
        args.serial = True
        await registered(args, cg, measure)
        return
    report = await measure(args, cg)
    print(json.dumps(report, ensure_ascii=True), flush=True)
    if report["status"] != "verified":
        raise SystemExit(1)


async def measure(args, cg, expected=None):
    report = {
        "schema": 1,
        "transport": "MCP in-memory / context standard",
        "concurrency": 1 if args.serial else BATCH,
        "queue": "native" if args.serial else "synthetic grouped",
        "backend": "NPU" if args.local_npu else "CPU TEXT",
        "model": ep.MODEL,
        "version": ep.REVISION,
        "space": ep.SPACE,
        "normalizer": NORMALIZER,
        "pairs": [],
        "capacity_changed": False,
    }
    with tempfile.TemporaryDirectory() as d:
        with patch.object(trees, "git", new=dated_git):
            e = fixture(Path(d))
        store = Store(policy.load(), existing=True) if args.local_npu else None
        replay = Replay(e, store, width=report["concurrency"])
        replay.expected = expected
        try:
            if store:
                check(
                    store.cfg.local_order
                    and ep.compatible(store)
                    and local_order.present(),
                    "device unavailable",
                )
            if args.sharing:
                report.update(schema=2, normalizer="atlas-input-v1")
                await replay.run(report, False, sharing=True)
            else:
                await replay.run(report, args.control_only)
            report["status"] = "verified"
        except BaseException as exc:  # noqa: BLE001 - never emit private exception messages
            report["reason"] = failure(exc)
        finally:
            if hasattr(e, "rag_pairs"):
                e.rag_pairs.clear()
            await e.close()
            e.db.close()
            if store:
                if expected and (
                    getattr(store, "npu_retirement", None)
                    or getattr(store, "workload_tokens", None)
                ):
                    report.update(status="aborted", reason="device cleanup pending")
                store.db.close()
            peak = int((cg / "memory.peak").read_text())
            report.update(
                client_peak_bytes=peak,
                npu_peak_bytes=replay.peak or None,
                peak_bound_bytes=peak + replay.peak,
                npu_packets=replay.packets,
                busy=replay.busy,
                lease_wait_ms=round(replay.wait_ms, 2),
            )
            if peak + replay.peak > LIMIT or "status" not in report:
                report["status"] = "aborted"
                report["independent_review_candidate"] = False
                report.setdefault("reason", "memory guard")
        return report


if __name__ == "__main__":
    asyncio.run(main())

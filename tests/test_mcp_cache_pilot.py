"""No device, production data or live service in regression tests."""

import asyncio
import copy
import json
import os
from decimal import Decimal
from unittest.mock import patch

import pytest

from worker import atlas, briefing, lab_workloads, local_order, memory
from worker.engine import client_dir

from . import mcp_cache_pilot as pilot
from .test_atlas import setup
from .test_context_delta import chat
from .test_file_view import commit
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import fixture, host, run


def test_private_cache_namespaces():
    cache = pilot.ScopedCache(True)
    stamp = ("demo", "codex", "opaque")
    scope = (
        os.getuid(),
        "demo",
        "policy",
        "revision",
        0,
        "index",
        "model",
        "version",
        "space",
    )
    token = pilot.CURRENT.set((scope, "a\u0308"))
    try:
        cache[stamp] = (10, (b"vector",))
        assert len(cache) == 1 and len(next(iter(cache))) == 32
        assert stamp not in pilot.ScopedCache(True)
        disabled = pilot.ScopedCache(False)
        disabled[stamp] = (10, ())
        assert not disabled and stamp not in disabled
        pilot.CURRENT.set((scope, "ä"))
        assert stamp in cache
        with patch.object(pilot, "NORMALIZER", "new"):
            assert stamp not in cache
        assert ("demo", "worker", "opaque") not in cache
        for i in range(len(scope)):
            pilot.CURRENT.set((scope[:i] + ("other",) + scope[i + 1 :], "ä"))
            assert stamp not in cache
        pilot.CURRENT.set((scope, "other"))
        assert stamp not in cache
    finally:
        pilot.CURRENT.reset(token)


def test_latency_safety_gate():
    times = pilot.summary(
        [pilot.Sample("digest", "CACHE", i / 2, i, False, True) for i in range(1, 61)]
    )
    assert times["stage_ms"] == {"median": 15.25, "p95": 28.5}
    assert times["full_ms"] == {"median": 30.5, "p95": 57}

    def warm(median, p95, hits=1):
        return {"full_ms": {"median": median, "p95": p95}, "modes": {"CACHE": hits}}

    cold = warm(100, 200, 0)
    assert pilot.passes(cold, warm(90, 200))
    assert not pilot.passes(cold, warm(90, 201))
    assert not pilot.passes(cold, warm(90.01, 199))
    assert not pilot.passes(cold, warm(80, 190, 0))
    cold = warm(100.014, 200, 0)
    assert pilot.passes(cold, warm(90.0126, 200))
    assert not pilot.passes(cold, warm(90.0127, 200))


@host
@run
async def test_bound_citations(e):
    setup(e)
    for i in range(5):
        (e.cwd / f"helper{i}.py").write_text(f"def add_item_{i}(): return {i}\n")
    commit(e.cwd)
    ref = chat(e)
    await atlas.refresh(e, "demo")
    scope = pilot.binding(e, "demo")
    sources = pilot.snapshot(e, scope[3])
    args = pilot.server.ContextOptions(chat_ref=ref, level="standard")
    result = await briefing.lookup(e, "demo", "add", "context", False, 5, options=args)
    assert len(result["untrusted_matches"]) == 5
    expected = pilot.verify(e, result, scope, sources)
    reordered = copy.deepcopy(result)
    reordered["untrusted_matches"].reverse()
    assert pilot.verify(e, reordered, scope, sources) != expected
    duplicate = copy.deepcopy(result)
    duplicate["untrusted_matches"][4] = duplicate["untrusted_matches"][3]
    assert pilot.verify(e, duplicate, scope, sources) != expected
    changed = copy.deepcopy(sources)
    first = result["untrusted_matches"][0]
    changed[first["path"]][1][first["line"] - 1] += b"changed"
    assert pilot.verify(e, result, scope, changed) != expected
    answer = result | {"answer": {"status": "INSUFFICIENT"}}
    assert pilot.verify(e, answer, scope, sources) != expected
    forged = copy.deepcopy(result)
    forged["untrusted_matches"][0]["end_line"] += 1
    with pytest.raises(RuntimeError):
        pilot.verify(e, forged, scope, sources)
    with pytest.raises(RuntimeError):
        pilot.verify(e, result | {"project": "other"}, scope, sources)
    with (
        patch.object(e.providers, "data_allowed", return_value=False),
        pytest.raises(ValueError),
    ):
        pilot.verify(e, result, scope, sources)
    with patch.object(atlas, "epoch", return_value=9), pytest.raises(RuntimeError):
        pilot.verify(e, result, scope, sources)
    path = result["untrusted_matches"][0]["path"]
    e.db.execute("UPDATE rag_files SET oid=? WHERE path=?", ("0" * 40, path))
    with pytest.raises(RuntimeError, match="source revision"):
        pilot.verify(e, result, scope, sources)
    e.db.execute("UPDATE rag_files SET oid=? WHERE path=?", (sources[path][0], path))
    (e.cwd / "app.py").write_text("def add(a,b): return a+b\n")
    commit(e.cwd)
    with pytest.raises(RuntimeError):
        pilot.verify(e, result, scope, sources)


@host
@run
async def test_real_mcp_on_cpu(e):
    report = {"pairs": []}
    replay = pilot.Replay(e, None)
    with patch.object(
        memory, "embed", side_effect=AssertionError("device access")
    ) as device:
        await replay.run(report, True)
    device.assert_not_called()
    assert report["control"]["modes"] == {"TEXT": 60}
    assert report["control"]["relevant_at_5"] == 45
    assert (
        report["control"]["negative_with_hits"] == 0
        and report["control"]["empty"] == 15
    )
    assert not e.rag_pairs and "inspect_valve" not in json.dumps(report)
    assert e.db.execute("SELECT COUNT(*) FROM rag_patterns").fetchone()[0] == 0


@host
@run
async def test_native_fifo_and_same_order_scan(e):
    setup(e)
    await atlas.refresh(e, "demo")
    cache = e.rag_pairs = pilot.ScopedCache(True)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=fake),
    ):
        while await atlas.fill(e, "demo"):
            pass
        scope = pilot.binding(e, "demo")

        async def submit(i):
            q = f"add function {i}"
            token = pilot.CURRENT.set((scope, q))
            try:
                return await briefing.rerank(e, "demo", [], q, 2, global_index=True)
            finally:
                pilot.CURRENT.reset(token)

        # Repeated Git subprocesses add no coverage to the eviction trace.
        # HEAD changes are exercised on both real repositories separately.
        with patch.object(memory, "head", return_value=scope[3]):
            assert await submit(0) == "NPU" and await submit(0) == "CACHE"
            for i in range(1, 60):
                assert await submit(i) == "NPU"
            assert len(cache) == 32
            for i in range(60):
                assert await submit(i) == "NPU"
            assert await submit(59) == "CACHE"
            token = pilot.CURRENT.set((scope, "expiry sweep"))
            try:
                for key, (_, vectors) in list(cache.items()):
                    cache[key] = (0, vectors)
            finally:
                pilot.CURRENT.reset(token)
            assert await submit(59) == "NPU"
            assert len(cache) == 1


def test_lease_never_replays_dispatched_request():
    replay = pilot.Replay(None, object())

    async def busy_after_send(rows):
        raise lab_workloads.Busy()

    async def acquired(_, operation, rows):
        return await operation(rows)

    replay.lease = acquired
    with pytest.raises(lab_workloads.Busy):
        asyncio.run(replay.scheduled(None, busy_after_send, []))
    assert replay.busy == 0


@host
@run
async def test_warm_cache_isolated_across_real_roots_and_head(e):

    setup(e)
    first = e.cwd
    second = first.parent / "second"
    second.mkdir()
    other = fixture(second)
    setup(other)
    e.cfg.allowed_projects["other"] = other.cfg.allowed_projects["demo"]
    e.register(other.cwd, "other")
    await other.close()
    other.db.close()
    e.rag_pairs = pilot.ScopedCache(True)
    query = "add"

    async def read(pid):
        await atlas.refresh(e, pid)
        while await atlas.fill(e, pid):
            pass
        token = pilot.CURRENT.set((pilot.binding(e, pid), query))
        try:
            return await briefing.lookup(e, pid, query, "context", True, 5)
        finally:
            pilot.CURRENT.reset(token)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=fake),
    ):
        a = await read("demo")
        assert a["mode"] == "NPU" and (await read("demo"))["mode"] == "CACHE"
        with (
            patch.object(e.providers, "data_allowed", return_value=False),
            pytest.raises(ValueError),
        ):
            await briefing.lookup(e, "demo", query, "context", True, 5)
        token = client_dir.set(other.cwd)
        try:
            with pytest.raises(ValueError):
                await briefing.lookup(e, "demo", query, "context", True, 5)
            b = await read("other")
            assert b["project"] == "other" and b["mode"] == "NPU"
            assert (await read("other"))["mode"] == "CACHE"
        finally:
            client_dir.reset(token)
        assert (await read("demo"))["mode"] == "CACHE"
        (first / "app.py").write_text("def add(a,b):\n return a+b\n")
        commit(first)
        c = await read("demo")
        assert c["mode"] == "NPU" and c["revision"] != a["revision"]
        assert any(
            r["path"] == "app.py" and r["end_line"] == 2 for r in c["untrusted_matches"]
        )


def test_refuse_different_controls_and_no_raw_failure():
    class Mismatch(pilot.Replay):
        async def call(self, q, gold):
            return pilot.Sample("new", "TEXT", 2, 3, False, True)

    replay = Mismatch(None, None)
    replay.scope = ()
    control = [pilot.Sample("old", "TEXT", 2, 3, False, True)]
    with (
        patch.object(pilot, "binding", return_value=()),
        pytest.raises(pilot.PilotError, match="parity"),
    ):
        asyncio.run(replay.block([("sensitive question", None)], control))
    assert "sensitive" not in pilot.failure(
        ExceptionGroup("sensitive", [ValueError("sensitive")])
    )


@pytest.mark.parametrize(
    ("width", "better", "expected"), [(1, 3, False), (1, 4, True), (10, 5, False)]
)
def test_alternate_empty_cache_and_full_prime(width, better, expected):
    class Sequence(pilot.Replay):
        async def block(self, cases, control=None):
            cache = self.e.rag_pairs
            n = len(cases)
            hit = bool(cache)
            if control is None:
                assert not cache.enabled
            else:
                assert cache.enabled
                if n == 60:
                    order.append(hit)
                token = pilot.CURRENT.set(((os.getuid(), "fixture"), "test"))
                try:
                    cache[b"marker"] = True
                finally:
                    pilot.CURRENT.reset(token)
            self.counts = {"busy": 0}
            elapsed = 89 if hit and len(order) <= 3 * better else 100
            return [
                pilot.Sample(
                    "same",
                    "CACHE" if hit else "NPU",
                    1,
                    elapsed,
                    i % 4 == 3,
                    None if i % 4 == 3 else True,
                )
                for i in range(n)
            ]

    from types import SimpleNamespace

    order = []
    replay = Sequence(SimpleNamespace(), object(), width=width)
    report = {"pairs": []}
    asyncio.run(replay.experiment(range(60), report, False))
    assert order == [False, False, True, False, True, False] * 2 + [False, False, True]
    assert report["qualifying_pairs"] == better
    assert report["independent_review_candidate"] is expected
    assert report["pairs"][1]["first"] == "warm"


@pytest.mark.parametrize("control_only", [False, True])
@pytest.mark.parametrize("fault", ["wrong_source", "unexpected_hit", "missing_case"])
def test_bad_baseline_stops_before_warmup(control_only, fault):
    from types import SimpleNamespace

    class Broken(pilot.Replay):
        async def block(self, cases, control=None):
            assert control is None and not self.e.rag_pairs.enabled
            self.counts = {}
            rows = [
                pilot.Sample("same", "TEXT", 1, 2, i >= 45, True if i < 45 else None)
                for i in cases
            ]
            if fault == "wrong_source":
                rows[0].gold = False
            elif fault == "unexpected_hit":
                rows[-1].empty = False
            else:
                rows.pop()
            return rows

    replay = Broken(SimpleNamespace(), None)
    report = {"pairs": []}
    with pytest.raises(pilot.PilotError, match="control quality"):
        asyncio.run(replay.experiment(range(60), report, control_only))
    assert not report["pairs"] and not report.get("independent_review_candidate")
    assert "control" in report and not replay.e.rag_pairs.enabled


@host
def test_fail_closed_memory_and_parity(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["pilot"])
    monkeypatch.setattr(pilot, "guardrails", lambda: tmp_path)
    monkeypatch.setattr(pilot.logging, "disable", lambda *_: None)
    for reason in ("memory guard", "parity"):
        (tmp_path / "memory.peak").write_text(
            str(pilot.LIMIT + 1 if reason == "memory guard" else 10)
        )
        cache = pilot.ScopedCache(True)
        token = pilot.CURRENT.set(((os.getuid(), "fixture"), "test"))
        try:
            cache[b"only in memory"] = True
        finally:
            pilot.CURRENT.reset(token)

        async def fail(self, report, control_only, reason=reason, cache=cache):
            self.e.rag_pairs = cache
            report["independent_review_candidate"] = True
            if reason == "parity":
                raise pilot.PilotError(reason)

        monkeypatch.setattr(pilot.Replay, "run", fail)
        with pytest.raises(SystemExit) as exc:
            asyncio.run(pilot.main())
        report = json.loads(capsys.readouterr().out)
        assert not cache and exc.value.code == 1
        assert report["status"] == "aborted" and report["reason"] == reason
        assert not report["independent_review_candidate"]


def test_published_aggregate_evidence():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs" / "examples"
    identities = set()
    for backend in ("cpu", "npu", "control"):
        report = json.loads((root / f"mcp-cache-{backend}.json").read_text())
        identities.add(
            tuple(
                report[k]
                for k in (
                    "corpus",
                    "revision",
                    "version",
                    "index",
                    "space",
                    "normalizer",
                )
            )
        )
        assert report["status"] == "verified" and not report["capacity_changed"]
        assert (
            report["peak_bound_bytes"]
            == report["client_peak_bytes"] + (report["npu_peak_bytes"] or 0)
            <= pilot.LIMIT
        )
        control = report["control"]
        assert set(control["modes"]) == ({"NPU"} if backend == "npu" else {"TEXT"})
        assert control["n"] == 60 and control["relevant_at_5"] == 45
        assert control["negative_with_hits"] == 0 and control["empty"] == 15
        if backend == "control":
            assert not report["pairs"] and report["concurrency"] == 1
            continue
        assert len(report["pairs"]) == 5 and not report["independent_review_candidate"]
        assert (
            sum(p["threshold"] for p in report["pairs"])
            == report["qualifying_pairs"]
            == 0
        )
        timing = 0
        for i, pair in enumerate(report["pairs"]):
            assert pair["first"] == ("cold", "warm")[i % 2]
            for name in ("prime", "cold", "warm"):
                row = pair[name]
                assert set(row) == set(control) and row["modes"] == control["modes"]
                for key in ("n", "empty", "negative_with_hits", "relevant_at_5"):
                    assert row[key] == control[key]
            c, w = pair["cold"]["full_ms"], pair["warm"]["full_ms"]
            timing += int(
                Decimal(str(w["median"])) * 10 <= Decimal(str(c["median"])) * 9
                and w["p95"] <= c["p95"]
            )
        if backend == "npu":
            assert timing == 2 and report["short_repeat"]["modes"] == {"CACHE": 10}
    assert len(identities) == 1


def test_local_fifo_and_expiry_sweep_cannot_evict_another_principal():
    cache = pilot.ScopedCache(True)
    home = (os.getuid(), "demo", "grant", "revision")
    stamp = ("demo", "codex", "opaque")
    token = pilot.CURRENT.set((home, "first"))
    try:
        cache[stamp] = (1, (b"original",))
        key = next(iter(cache))
        for owner in ((os.getuid(), "other"), (os.getuid() + 1, "demo")):
            for i in range(60):
                pilot.CURRENT.set((owner + home[2:], str(i)))
                if key in cache or stamp in cache:
                    pytest.fail("cross-scope cache hit")
                for old, (expires, _) in list(cache.items()):
                    if expires <= 2:
                        cache.pop(old)
                if len(cache) >= 32:
                    cache.pop(next(iter(cache)))
                cache[stamp] = (10, (b"new",))
            assert len(cache) == 32
        pilot.CURRENT.set((home, "first"))
        assert len(cache) == 1 and cache[stamp] == (1, (b"original",))
    finally:
        pilot.CURRENT.reset(token)
    cache.clear()
    assert not cache


def test_recount_aggregate_without_trusting_report_verdict():
    from pathlib import Path

    from .mcp_cache_audit import audit

    root = Path(__file__).resolve().parents[1] / "docs/examples"
    reference = json.loads((root / "mcp-cache-control.json").read_bytes())
    for name in (
        "cpu",
        "scoped-cpu",
        "guarded-cpu",
        "checked-cpu",
        "serial-cpu",
        "checked-npu",
        "npu",
    ):
        report = json.loads((root / f"mcp-cache-{name}.json").read_bytes())
        result = audit(report, reference)
        assert result["decision"] == "KEEP_CAPACITY"
        assert result["qualified_pairs"] == result["warm_hits"] == 0
    assert result["timing_pairs"] == 2

    for patch_data in (
        {"status": "aborted"},
        {"independent_review_candidate": True},
        {
            "npu_peak_bytes": 1_800_000_001,
            "peak_bound_bytes": 1_800_000_001 + report["client_peak_bytes"],
        },
        {"epoch": reference["epoch"] + 1},
        {"version": "different"},
        {"pairs": report["pairs"][:4]},
        {"busy": 0},
        {"control": report["control"] | {"negative_with_hits": 1}},
    ):
        with pytest.raises(ValueError):
            audit(report | patch_data, reference)
    for field, value in (("threshold", True), ("first", "warm")):
        bad = copy.deepcopy(report)
        bad["pairs"][0][field] = value
        with pytest.raises(ValueError):
            audit(bad, reference)


def test_recount_rejects_recovered_or_ambiguous_evidence(monkeypatch, capsys):
    import io
    import sys
    from types import SimpleNamespace

    from . import mcp_cache_audit

    for data in (
        b'{"status":"aborted"}\n{"status":"verified"}',
        b'{"a":1,"a":2}',
        b"x" * 65537,
    ):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data)))
        assert mcp_cache_audit.main() == 1
        output = capsys.readouterr()
        assert output.err == "INVALID_EVIDENCE\n" and not output.out


def test_recount_can_only_recommend_review_of_four_clean_serial_pairs():
    """Synthetic boundary values for the calculator only."""
    from pathlib import Path

    from .mcp_cache_audit import audit

    root = Path(__file__).resolve().parents[1] / "docs/examples"
    reference = json.loads((root / "mcp-cache-control.json").read_bytes())
    report = json.loads((root / "mcp-cache-npu.json").read_bytes())
    report.update(
        concurrency=1,
        queue="native",
        busy=0,
        lease_wait_ms=0,
        npu_packets=671,
        qualifying_pairs=4,
        independent_review_candidate=True,
    )
    report["control"].update(npu_packets=60)
    for i, pair in enumerate(report["pairs"]):
        pair["threshold"] = i != 4
        for mode in ("prime", "cold", "warm"):
            warm = mode == "warm"
            pair[mode].update(
                busy=0,
                npu_packets=0 if warm else 60,
                modes={"CACHE" if warm else "NPU": 60},
                lease_wait_ms=0,
                full_ms={
                    "median": 90 if warm else 100,
                    "p95": 201 if warm and i == 4 else 200,
                },
                stage_ms={"median": 50, "p95": 120},
            )
    assert audit(report, reference)["decision"] == "INDEPENDENT_REVIEW_REQUIRED"
    report["pairs"][2]["warm"]["busy"] = 1
    report["busy"] = 1
    report["pairs"][2]["warm"]["lease_wait_ms"] = 750
    report["lease_wait_ms"] = 750
    with pytest.raises(ValueError):
        audit(report, reference)
    report["pairs"][2]["threshold"] = False
    report.update(qualifying_pairs=3, independent_review_candidate=False)
    assert audit(report, reference)["decision"] == "KEEP_CAPACITY"


def test_report_waits_are_consistent_with_leases():
    from worker.cache_evidence import audit, pinned

    reference = pinned("control")
    report = pinned("checked-npu")
    for value in (None, -1, 0, False, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            audit(report | {"lease_wait_ms": value}, reference)
    for field in ({"schema": True}, {"epoch": False}, {"reason": "rollback"}):
        with pytest.raises(ValueError):
            audit(report | field, reference)
    # This window has no lease refusals. The total includes other operations.
    report["control"]["lease_wait_ms"] = 1000
    with pytest.raises(ValueError):
        audit(report, reference)
    report["control"]["busy"] = 1
    with pytest.raises(ValueError):
        audit(report, reference)
    report["control"]["lease_wait_ms"] = 750
    assert audit(report, reference)["timing_pairs"] == 2


def test_replay_reference_is_a_fixed_pair_or_unavailable(tmp_path, monkeypatch):
    from worker import cache_evidence as evidence

    def recount():
        return evidence.published.__wrapped__()

    result = recount()
    npu, cpu = result["runs"]
    assert npu["timing_pairs"] == 2 and npu["short_hits"] == 10
    assert cpu["timing_pairs"] == 1 and cpu["short_hits"] == 0
    for row in result["runs"]:
        assert row["qualified_pairs"] == row["warm_hits"] == 0
        assert row["decision"] == "KEEP_CAPACITY"
        assert set(row) == {
            "backend",
            "decision",
            "peak_bound_bytes",
            "qualified_pairs",
            "timing_pairs",
            "short_hits",
            "warm_hits",
            "warm_requests",
            "sha256",
        }
    original = evidence.EXAMPLES
    monkeypatch.setattr(evidence, "EXAMPLES", tmp_path)
    assert recount() is None
    for key in evidence.PINS:
        name = f"mcp-cache-{key}.json"
        (tmp_path / name).write_bytes((original / name).read_bytes())
    assert recount() == result
    file = tmp_path / "mcp-cache-checked-npu.json"
    file.write_bytes(file.read_bytes() + b" ")
    assert recount() is None
    file.unlink()
    file.symlink_to(original / file.name)
    assert recount() is None

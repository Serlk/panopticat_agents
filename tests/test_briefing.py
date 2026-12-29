import asyncio
import json
import socket
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

import observe as hook
from worker import (
    atlas,
    briefing,
    ipc,
    local_order,
    memory,
    server,
    trees,
)

from .test_atlas import setup
from .test_file_view import commit
from .test_memory import fake
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run, submit


@host
@run
async def test_mcp(e):
    setup(e)
    (e.cwd / "motor.py").write_text(
        "def prime_motor(): pass\ndef start(): return prime_motor()"
    )
    commit(e.cwd)
    m = server.build(e)

    async def lookup(action, q):
        return (
            await m.call_tool(
                "memory_search", {"action": action, "query": q, "semantic": False}
            )
        )[1]["untrusted_matches"]

    assert (await lookup("symbol", "prime_motor"))[0]["line"] == 1
    assert (await lookup("impact", "prime_motor"))[0]["symbol"] == "start"
    assert (await lookup("dependencies", "start"))[0]["references"] == ["prime_motor"]
    assert not (await lookup("symbol", "leaked"))
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=AsyncMock(side_effect=fake)),
    ):
        reply = await briefing.lookup(e, "demo", "prime motor", "context", True, 3)
        assert reply["mode"] == "NPU" and reply["untrusted_matches"]
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(ValueError):
        await briefing.lookup(e, "demo", "start", "symbol", False, 3)


@host
@run
async def test_automatic_chat(e):
    setup(e)
    (e.cwd / "motor.py").write_text("def prime_motor(): pass")
    commit(e.cwd)
    await atlas.refresh(e, "demo")
    sock = e.root / "local.sock"
    wire = socket.socket

    class Local(wire):
        def connect(self, addr):
            return super().connect(str(sock))

    with patch.object(Path, "cwd", return_value=e.cwd):
        async with await ipc.listen(e, sock, reload=False):
            with patch.object(hook.socket, "socket", Local):
                obj = {
                    "hook_event_name": "UserPromptSubmit",
                    "cwd": str(e.cwd),
                    "turn_id": "test",
                    "session_id": "fixture",
                    "prompt": "Please debug prime_motor syntheticfixture",
                }
                response = await asyncio.to_thread(hook.send, obj)
                assert "motor.py#L1" in str(response)
                assert "syntheticfixture" not in str(response) + str(e.events())
                assert not hook.anchors(
                    {"prompt": "password=synthetic-fixture prime motor"}
                )
                assert not hook.anchors({"prompt": "ok"})


@host
@run
async def test_worker_scope_and_optional_npu(e):
    setup(e)
    k = Fake("kimi")
    c = Fake("codex")
    configure(e, c, k)
    e.cfg.task_timeout = 120
    add = {"kind": "analyze", "paths": ["app.py"], "role": "researcher"}
    for agent in (c, k):
        t = await submit(e, provider=agent.id, **add)
        assert t["status"] == "COMPLETED" and t["attempts"][0]["rag"]["selected"]
        assert t["attempts"][0]["rag_assigned"] is True
        p = agent.calls[-1][0]
        assert "Untrusted navigation" in p and "test_app.py" not in p
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=AsyncMock(side_effect=TimeoutError)),
    ):
        t = await submit(e, provider="kimi", kind="research")
        assert (
            t["status"] == "COMPLETED" and t["attempts"][0]["rag"]["mode"] == "OFFLINE"
        )
    e.cfg.agent_rag = False
    t = await submit(e, provider="codex", **add)
    assert (
        t["attempts"][0]["rag_assigned"] is False
        and t["attempts"][0]["rag"]["mode"] == "DISABLED"
        and "Untrusted navigation" not in c.calls[-1][0]
    )


@host
@run
async def test_revocation_during_selection(e):
    setup(e)
    e.cfg.task_timeout = 120
    c = Fake("codex")
    configure(e, c)

    async def change(inputs):
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        return await fake(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=change),
    ):
        await submit(e, provider="codex", kind="analyze")
    assert not c.calls


def test_relevance_and_efficiency():
    files = {f"f{i}.py": f"def lookup{i}(): return 42".encode() for i in range(50)}
    files["motor.py"] = b"def prime_motor(): pass\ndef start(): return prime_motor()"
    files["test_motor.py"] = b"def test_prime_motor(): prime_motor()"
    rows = [r for batch in atlas.compile_page(files).values() for r in batch]
    result = briefing.pack(briefing.rank(rows, "prime_motor"), 4, 680)
    assert result[0]["symbol"] == "prime_motor"
    assert {"test_motor.py", "motor.py"} == {r["path"] for r in result}
    size = len(briefing.encode(result).encode())
    assert (
        size <= 680
        and size
        < len(
            briefing.encode([briefing.projection(r, "context") for r in rows]).encode()
        )
        / 4
    )
    assert not briefing.rank(rows, "unrelated")
    assert not briefing.pack(briefing.rank(rows, "prime_motor"), 4, 12)


@host
@run
async def test_local_strata_and_reviewer_exclusion(e):
    class Local(Fake):
        def models(self, cfg):
            return [cfg.strata.model]

        async def invoke(self, *args, guard):
            guard()
            return await super().invoke(*args)

    local = Local("strata", local=True)
    configure(e, Fake("codex"), local)
    e.cfg.strata.enabled = True
    e.cfg.allowed_projects["demo"].strata_readonly = True
    t = await submit(
        e,
        provider="strata",
        role="researcher",
        kind="analyze",
        local_only=True,
        paths=["app.py"],
    )
    assert t["read_index"] and t["status"] == "COMPLETED"
    assert t["model"] == e.cfg.strata.model
    fields = json.loads(local.calls[0][0])
    assert fields["untrusted_navigation"][0]["path"] == "app.py"
    assert "test_app.py" not in local.calls[0][0]
    assert await briefing.augment(e, {"advisory": {"x": 1}}, None, {}, "keep") == "keep"


@host
@run
async def test_history_binding(e):
    from worker import supervision

    from .test_system import job

    async def read(cfg, folder, prompt, sid, execute):
        assert (await execute({"tool": "read_file", "path": "app.py"}))["text"]
        prefix = "USEFUL — " if "Verify analysis" in prompt else ""
        return "s", {"summary": prefix + "app.py subtracts in add."}, 100

    setup(e)
    configure(e, Fake("codex", read), Fake("kimi", read))
    e.cfg.codex_supervision = True
    rev = trees.pinned(e.project("demo"))[0]
    src = e.submit(
        job(
            provider="kimi",
            kind="analyze",
            paths=["app.py"],
            static_read=True,
            expected_revision=rev,
        ),
        shared_scope=True,
    )
    await e.live[src["task_id"]]
    supervision.tick(e)
    review = e.all()[0]
    await e.live[review["task_id"]]
    supervision.tick(e)
    assert supervision.rating(e.get(src["task_id"])) == 1
    assert not briefing.verified(e, "demo", rev, "codex", {"test_app.py"})
    assert not briefing.verified(e, "demo", "0" * 40, "codex", {"app.py"})
    assert (
        briefing.verified(e, "demo", rev, "kimi", {"app.py"})[0]["fact"]
        == "app.py subtracts in add."
    )
    found = await briefing.lookup(e, "demo", "add", "similar_tasks", False, 3)
    assert found["untrusted_matches"][0]["task_id"] == src["task_id"]
    t = e.get(src["task_id"])
    t["summary"] = "different"
    e.save(t)
    assert not briefing.verified(e, "demo", rev, "kimi", {"app.py"})


def test_metrics_measured_groups_only(e):
    from worker import supervision, usage

    from .test_lab_metrics import sample_environment

    jobs = []
    for i, cost in enumerate((100, 110, 150, 90, 120, 190)):
        jobs.append(
            {
                "task_id": str(i),
                "status": "COMPLETED",
                "project": "demo",
                "kind": "analyze",
                "phase": "analyze",
                "owner": "codex",
                "attempts": [
                    {
                        "provider": "codex",
                        "model": "test",
                        "environment_schema": 1,
                        "execution_env": sample_environment(),
                        "end": 2,
                        "failed": False,
                        "transport_usage": {
                            "input_tokens": cost - 10,
                            "output_tokens": 10,
                            "cached_input_tokens": 1,
                        },
                        "rag": {
                            "mode": "NPU" if i >= 3 else "DISABLED",
                            "selected": int(i >= 3),
                            "tool_calls": 1,
                        },
                    }
                ],
            }
        )
    assert not usage.rag_report(e, jobs)[0]["matched"]
    for row in jobs:
        row["root"] = str(e.cwd)
        row["base_revision"] = "a" * 40
        row["attempts"][0]["assigned_base"] = row["base_revision"]
        row["operator_rating"] = {"stamp": supervision.stamp(row), "value": 1}
    assert usage.rag_report(e, jobs[:-1])[0]["matched"] == 0
    briefing.record(e, "demo", "mcp", "NPU", 0, [{"path": "private.py"}], candidates=12)
    r = usage.rag_report(e, jobs)[0]
    assert r["matched"] == 3 and r["actual"] == 400 and r["baseline"] == 330
    assert r["npu"] == r["mcp"] == 1 and r["calls"] == 6
    assert "private.py" not in str(e.events())
    jobs[-1]["base_revision"] = "b" * 40
    assert not usage.rag_report(e, jobs)[0]["matched"]
    jobs[-1]["base_revision"] = "a" * 40
    rating = jobs[-1].pop("operator_rating")
    from unittest.mock import patch

    with patch.object(supervision, "outcome", return_value=1):
        assert not usage.rag_report(e, jobs)[0]["matched"]
    jobs[-1]["operator_rating"] = rating
    last = jobs[-1]["attempts"][0]
    for base in (None, "b" * 40):
        last["assigned_base"] = base
        assert not usage.rag_report(e, jobs)[0]["matched"]
    last["assigned_base"] = "a" * 40
    last["profile_version"] = 2
    assert not usage.rag_report(e, jobs)[0]["matched"]
    last.pop("profile_version")
    env = last.pop("execution_env")
    assert not usage.rag_report(e, jobs)[0]["matched"]
    last["execution_env"] = env | {"signature": "a" * 64}
    assert not usage.rag_report(e, jobs)[0]["matched"]
    last["execution_env"] = env
    counts = last["transport_usage"]
    counts.update(requests=2, measured_requests=2, complete_requests=0)
    partial = usage.rag_report(e, jobs)[0]
    assert partial["measured"] == 5 and not partial["matched"]
    assert partial["partial"] == 1 and partial["input"] + partial["output"] == 760
    single = usage.rag_report(e, jobs[-1:])[0]
    assert single["measured"] == 0 and single["input"] + single["output"] == 190
    counts["complete_requests"] = 2
    assert usage.rag_report(e, jobs)[0]["matched"] == 3
    jobs[-1]["attempts"][0]["provider"] = "kimi"
    assert not usage.rag_report(e, jobs)[0]["matched"]


@host
@run
async def test_whole_index_exact_and_semantic(e):
    from .test_memory import vector

    setup(e)
    await atlas.refresh(e, "demo")
    with e.transaction():
        e.db.executemany(
            "INSERT INTO rag_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                (
                    "demo",
                    f"y{i:04d}.py",
                    0,
                    "code",
                    1,
                    2,
                    "check_more",
                    "[]",
                    json.dumps(list(atlas.keywords("check_more"))),
                    str(i),
                    vector(False),
                )
                for i in range(1900)
            ),
        )
        e.db.execute(
            "INSERT INTO rag_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                "demo",
                "z.py",
                0,
                "code",
                1,
                2,
                "check",
                json.dumps(
                    [
                        "one",
                        "two",
                        "three",
                        "four",
                        "five",
                        "six",
                        "very_late_reference",
                    ]
                ),
                "[]",
                "z",
                vector(True),
            ),
        )
    for action, q in (
        ("symbol", "check"),
        ("impact", "very_late_reference"),
        ("dependencies", "z.py"),
    ):
        results = await briefing.lookup(e, "demo", q, action, False, 4)
        assert results["untrusted_matches"][0]["path"] == "z.py"
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake),
    ):
        results = await briefing.lookup(
            e, "demo", "семантическое совпадение", "context", True, 4
        )
        assert (
            results["mode"] == "NPU"
            and results["untrusted_matches"][0]["path"] == "z.py"
        )


@host
@run
async def test_cached_blobs_and_checkpoints(e):
    setup(e)
    await atlas.refresh(e, "demo")
    c = Fake("codex")
    configure(e, c)
    with patch.object(atlas, "compile_page", side_effect=AssertionError):
        t = await submit(e, provider="codex", kind="analyze", paths=["app.py"])
        assert t["attempts"][0]["rag"]["selected"]
    t = e.task(t["task_id"])
    prompt = await briefing.augment(
        e, t, e.cfg, {"app.py": trees.encode(b"def unrelated(): pass")}, "original"
    )
    assert prompt == "original"
    import time

    with patch.object(
        briefing, "inspect_files", side_effect=lambda *a: time.sleep(0.6)
    ):
        started = time.monotonic()
        assert await briefing.augment(e, t, e.cfg, {}, "keep", 1) == "keep"
        assert time.monotonic() - started < 0.5
        assert t["attempts"][-1]["rag"]["mode"] == "UNAVAILABLE"


@host
@run
async def test_policy_rechecked_at_return(e):
    setup(e)
    await atlas.refresh(e, "demo")
    e.live_memory_config = True
    with (
        patch(
            "worker.policy.load",
            return_value=e.cfg.model_copy(update={"agent_rag": False}),
        ),
        pytest.raises(ValueError, match="configuration changed"),
    ):
        await briefing.lookup(e, "demo", "add", "symbol", False, 2)


def test_navigation_work_to_cover_distinct_sources():
    # Redundant document variants, one implementation, one test and one decision.
    docs = {
        f"manual{i:02d}.md": b"# Retry queue\nretry queue configuration"
        for i in range(32)
    }
    docs.update(
        {
            "worker.py": b"def retry_queue(): schedule()",
            "test_queue.py": b"def test_retry_queue(): retry_queue()",
            "decisions.md": b"# Retry queue\nScheduling policy",
        }
    )
    rows = [r for values in atlas.compile_page(docs).values() for r in values]
    hits = briefing.rank(rows, "retry queue")
    chosen = briefing.pack(hits, 4, 700)
    required = {"doc", "code", "test", "decision"}

    def reads(paths):
        found = set()
        for i, r in enumerate(paths, 1):
            # One simulated navigation read per source in ranked order.
            found.add(r["kind"])
            if found == required:
                return i
        return float("inf")

    baseline = [briefing.projection(r, "context") for r in hits]
    print(
        "ordered reads",
        reads(baseline),
        "packed",
        reads(chosen),
        "bytes",
        len(briefing.encode(baseline)),
        len(briefing.encode(chosen)),
    )
    assert reads(chosen) == 4 and reads(baseline) > 2 * reads(chosen)
    assert len(briefing.encode(chosen).encode()) <= 700


@host
@run
async def test_npu_bounded_reuse(e):
    setup(e)
    await atlas.refresh(e, "demo")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as calls,
    ):
        one = await briefing.lookup(e, "demo", "add", "context", True, 4)
        async with local_order.NPU:
            two = await briefing.lookup(e, "demo", "add", "context", True, 4)
        assert not atlas.idle(e)
        e.rag_idle_after = 0
        assert atlas.idle(e)
        assert one["untrusted_matches"] == two["untrusted_matches"]
        assert one["mode"] == "NPU" and two["mode"] == "CACHE" and calls.call_count == 1
        assert all("add" not in repr(k[:2]) for k in e.rag_pairs)
        for k, (_, v) in e.rag_pairs.items():
            e.rag_pairs[k] = (0, v)
        assert (await briefing.lookup(e, "demo", "add", "context", True, 4))[
            "mode"
        ] == "NPU"


@host
@run
async def test_cached_labels_cannot_cross_blob_replacement(e):
    setup(e)
    await atlas.refresh(e, "demo")
    oid = e.db.execute(
        "SELECT oid FROM rag_files WHERE project='demo' AND path='app.py'"
    ).fetchone()[0]
    expected = {"app.py": oid}
    assert await briefing.candidates_for(e, "demo", paths=expected)
    with e.transaction():
        e.db.execute("UPDATE rag_files SET oid=? WHERE path='app.py'", ("a" * 40,))
        e.db.execute("UPDATE rag_units SET symbol='other_version' WHERE path='app.py'")
    assert not await briefing.candidates_for(e, "demo", paths=expected)
    assert not await briefing.candidates_for(
        e, "demo", atlas.keywords("add"), paths=expected
    )

"""Public fixtures. No live clients, provider credentials or training data."""

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from worker import trees

from .test_context_delta import chat
from .test_file_view import commit
from .test_read_reuse import PART, rated, send, start
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def delegate(e, m, ref, **kw):
    args = PART | {
        "static_read": True,
        "closed_inputs": True,
        "expected_revision": trees.head(e.cwd),
        "chat_ref": ref,
    }
    return (await m.call_tool("project_delegate", args | kw))[1]


@run
async def test_delegate_receipt(e):
    _, m, ref = start(e)
    source = await rated(e, m, ref)
    replay = await delegate(e, m, ref)
    assert replay["reuse"]["source_task"] == source["task_id"]
    assert not replay["summary"] and not replay["approval"]
    (e.cwd / "test_app.py").write_text("assert 4 == 4\n")
    commit(e.cwd)
    later = chat(e, turn="later")
    args = {"request_id": "f" * 32}
    result = await delegate(e, m, later, **args)
    assert result["status"] == "COMPLETED" and result["owner"] == "kimi"
    r = result["reuse"]
    assert result["task_id"] == r["source_task"] == source["task_id"]
    assert (
        result["base_revision"]
        == r["source_revision"]
        != r["requested_revision"]
        == trees.head(e.cwd)
    )
    assert r["untrusted_summary"] and r["review_task"] == source["codex_rating"]["task"]
    assert (await delegate(e, m, later, **args)) == result
    assert len(e.all()) == 2
    with pytest.raises(ToolError, match="request id conflict"):
        await delegate(e, m, later, **args, criteria=["Other criteria"])
    review = e.task(r["review_task"])
    review["attempts"][0]["inspection"]["files_read"] = {}
    e.save(review)
    with pytest.raises(ToolError):
        await delegate(e, m, later, **args)
    replay = await delegate(
        e, m, ref, expected_revision=trees.head(e.cwd), request_id="9" * 32
    )
    assert not replay["reuse"] and not replay["summary"]
    assert len(e.all()) == 3
    await e.live[replay["task_id"]]


@run
async def test_same_id_no_report_after_revocation(e):
    _, m, ref = start(e)
    source = await rated(e, m, ref)
    source.pop("read_proof")
    e.save(source)
    result = await delegate(e, m, ref)
    assert result["task_id"] == source["task_id"] and result["status"] == "COMPLETED"
    assert not result["reuse"] and not result["summary"] and not result["inspection"]
    assert len(e.all()) == 2


@run
async def test_shared_contract_turns(e):
    _, m, ref = start(e)
    result = await delegate(e, m, ref, request_id="2" * 32)
    assert not result["reuse"]
    turn = chat(e, turn="other")
    job = (await send(e, m, turn))["parts"][0]
    assert job["task_id"] == result["task_id"]
    second = chat(e, session="elsewhere", turn="different")
    separate = await delegate(e, m, second)
    assert separate["task_id"] != result["task_id"]
    await e.close()


@run
async def test_closed_reject_incompatible_settings(e):
    _, m, ref = start(e)
    for key, value in {
        "kind": "task",
        "role": "developer",
        "provider": "kimi",
        "depends_on": ["a" * 32],
        "risk": "critical",
        "complexity": "small",
        "request_id": "bad",
        "static_read": False,
        "closed_inputs": "true",
        "paths": ["./app.py", "app.py"],
        "script_name": "draft.py",
    }.items():
        with pytest.raises(ToolError):
            await delegate(e, m, ref, **{key: value})
    assert not e.all()


def opt_in(e):
    from worker import profiles

    from .test_providers import Fake, configure

    configure(e, Fake("kimi"), Fake("codex"))
    e.register(e.cwd, "demo")
    e.cfg.local_order = True
    profiles.change(
        e,
        "demo",
        'schema_version=1\nproject_id="demo"\nsemantic_shadow=true\n',
        0,
        commit=True,
    )


@run
async def test_checked_before_adapter(e):
    from unittest.mock import patch

    from worker import center
    from worker import semantic_preflight as sp

    from .test_system import submit

    opt_in(e)
    events = []

    async def record(*args):
        events.append([x for x in e.events() if x["event_type"] == "TASK_PREFLIGHT"])
        return "example", {"summary": "fixture"}, 3

    adapter = e.providers.adapters["kimi"]
    adapter.action = record
    with patch.object(sp.semantic, "shadow", return_value=None):
        first = await submit(e, provider="kimi", kind="research")
        second = await submit(e, provider="kimi", kind="research")
    assert len(events) == 2 and len(events[-1]) == 2, (first["status"], events)
    hint = second["related_reads"][0]
    assert (
        hint["task_id"] == first["task_id"]
        and hint["classification"] == "POSSIBLE_DUPLICATE"
    ), hint
    assert not second["depends_on"] and first["task_id"] != second["task_id"]
    assert "Fix add" not in repr(events) and first["task_id"] not in adapter.calls[1][0]
    assert sp.project_views(e, center.view)[0]["related_reads"] == [hint]
    e.save(first | {"cleaned": True})
    assert sp.project_views(e, center.view)[0]["related_reads"] == []


@run
async def test_cache_preflight(e):
    from unittest.mock import patch

    from worker import memory
    from worker import semantic_cache as cache
    from worker import semantic_preflight as sp

    from .test_experience import persist, synthetic_analysis
    from .test_memory import vector

    opt_in(e)
    pin, p, git, _ = memory.scope(e, "demo", False)
    rev = memory.head(git)
    t = synthetic_analysis(
        e,
        task="inspect motor",
        static_read=False,
        status="RUNNING",
        profile={"version": pin[0]},
        history_binding=sp.admin.identity(e.cwd),
        history_policy=sp.trees.digest([]),
    )
    prior = t | {
        "task_id": "b" * 32,
        "task": "check engine",
        "status": "COMPLETED",
        "criteria": ["new"],
    }
    persist(e, t)
    persist(e, prior)
    profile = sp.ep.resolve(p, "related", t["task"], None)
    e.query_vectors = {}
    with (
        patch.object(sp.semantic.routing, "changed", return_value=False),
        patch.object(memory, "embed", side_effect=AssertionError),
    ):
        for agent in ("codex", "kimi"):
            namespace = cache.vector_namespace(
                "demo", "shadow:tasks-v2:" + agent, rev, pin, profile
            )
            for role, title in (("document", t["task"]), ("document", prior["task"])):
                cache.put(
                    e.query_vectors,
                    (*namespace, cache.digest({"task": role, "text": title})),
                    vector(),
                )
            sp.check(e, t)
            if agent == "codex":
                assert not t["related_reads"]
        hint = t["related_reads"][0]
        assert hint["cosine"] == 1 and hint["classification"] == "RELATED_TASK"
        assert set(hint["differences"]) == {"task", "criteria"}
        for k, v in (
            ("local_only", True),
            ("project", "other"),
            ("repository_id", "sub"),
            ("root", "other"),
            ("cleaned", True),
            ("static_read", True),
        ):
            persist(e, prior | {k: v})
            sp.check(e, t)
            assert not t["related_reads"]
        persist(e, prior | {"base_revision": "f" * 40})
        sp.check(e, t)
        assert t["related_reads"][0]["classification"] == "STALE_RESULT"
        e.signal(t["task_id"], "cancel")
        with pytest.raises(ValueError):
            sp.check(e, t)


@run
async def test_replay_is_pinned_past_candidate_window(e):
    from unittest.mock import patch

    from worker import read_reuse, supervision

    _, m, ref = start(e)
    a = await delegate(e, m, ref, request_id="1" * 32)
    await e.live[a["task_id"]]
    b = await delegate(e, m, ref, request_id="2" * 32)
    await e.live[b["task_id"]]
    assert a["task_id"] != b["task_id"]
    # Two independent completions before either has a rating.
    for _ in range(2):
        supervision.tick(e)
        await e.live[e.all()[0]["task_id"]]
    supervision.tick(e)
    for i, job in enumerate((a, b), 1):
        receipt = await delegate(e, m, ref, request_id=str(i) * 32)
        assert receipt["reuse"]["source_task"] == job["task_id"]
    alias = await delegate(e, m, ref, request_id="3" * 32)
    with patch.object(read_reuse, "candidates", return_value={}):
        assert await delegate(e, m, ref, request_id="3" * 32) == alias
    assert len(e.all()) == 4


@run
async def test_running_single_slot(e):
    import asyncio

    from .test_read_reuse import inspect

    _, m, ref = start(e)
    e.cfg.max_parallel_tasks = 1
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold(*args):
        entered.set()
        await release.wait()
        return await inspect(*args)

    e.providers.adapters["kimi"].action = hold
    result = await delegate(e, m, ref)
    try:
        await asyncio.wait_for(entered.wait(), 4)
        later = await delegate(e, m, chat(e, turn="later"))
        assert later["task_id"] == result["task_id"] and later["status"] == "RUNNING"
    finally:
        release.set()
        await e.live[result["task_id"]]
        await e.close()


def test_indexed_scope(e):
    plan = e.db.execute(
        "EXPLAIN QUERY PLAN SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 48",
        ("demo",),
    )
    assert "jobs_by_project" in repr([row[3] for row in plan])

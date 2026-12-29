"""Synthetic disposable repositories and controlled adapters only."""

import asyncio
from copy import deepcopy
from unittest.mock import patch

import pytest
from worker import center, local_order, memory, semantic
from worker import semantic_preflight as sp
from worker.engine import Job

from .test_experience import persist
from .test_memory import vector
from .test_preflight import opt_in
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def launch(e, title):
    key = e.submit(
        Job(
            project="demo",
            task=title,
            kind="research",
            provider="kimi",
            criteria=["Inspect only"],
        )
    )["task_id"]
    await e.live[key]
    return e.task(key)


async def original(e):
    opt_in(e)
    with patch.object(semantic, "start_shadow"):
        first = await launch(e, "inspect engine")
    assert first["status"] == "COMPLETED"
    return first


@run
async def test_live_cold_cache_and_persisted_links(e):
    first = await original(e)
    adapter = e.providers.adapters["kimi"]
    dispatched, started, release, done = (asyncio.Event() for _ in range(4))
    batches = []

    async def device(inputs):
        batches.append(inputs)
        started.set()
        await release.wait()
        return [vector()] * len(inputs)

    async def execute(*args):
        dispatched.set()
        await done.wait()
        return "fixture", {"summary": "result"}, 1

    adapter.action = execute
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=device),
    ):
        second = asyncio.create_task(launch(e, "check motor"))
        try:
            await asyncio.wait_for(asyncio.gather(started.wait(), dispatched.wait()), 5)
            assert not second.done()
            assert [r["text"] for r in batches[0]] == ["check motor", "inspect engine"]
            assert "inspect engine" not in adapter.calls[1][0]
            job = e.all()[0]
            before = deepcopy(job)
            release.set()
            await e.semantic_shadows["demo"]
            assert e.get(job["task_id"]) == before  # no competing job write
        finally:
            release.set()
            done.set()
        task = await second
    assert task["status"] == "COMPLETED" and not task["depends_on"]
    assert task["owner"] == "kimi" and not task.get("approval")
    assert len(adapter.calls) == 2
    (hint,) = task["related_reads"]
    assert hint["source"] == "NPU" and hint["task_id"] == first["task_id"]
    assert (
        hint["lexical"] == 0 and hint["cosine"] == 1 and hint["differences"] == ["task"]
    )
    assert hint["classification"] == "RELATED_TASK"
    assert sp.project_views(e, center.view)[0]["related_reads"] == [hint]
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    assert sp.project_views(e, center.view)[0]["related_reads"] == []
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    e.cfg.allowed_projects["demo"].exclude = ["different.py"]
    assert sp.project_views(e, center.view)[0]["related_reads"] == []
    events = [x for x in e.events() if x["event_type"] == "SEMANTIC_SHADOW"]
    assert (
        events
        and "inspect engine" not in repr(events)
        and "check motor" not in repr(events)
    )


async def snapshot(e):
    first = await original(e)
    t = first | {
        "status": "RUNNING",
        "task_id": "9" * 32,
        "task": "check motor",
        "created": first["created"] + 1,
    }
    persist(e, t)
    pin, p, _, _ = memory.scope(e, "demo", False)
    return t, first, pin, p


@run
async def test_filters_before_hardware_and_preserves_cache_keys(e):
    t, first, pin, p = await snapshot(e)
    for i, attrs in enumerate(
        [
            {"local_only": True},
            {"static_read": True},
            {"root": "elsewhere"},
            {"scope_policy": "different"},
            {"history_binding": "other"},
            {"history_policy": "other"},
            {"repository_id": "other"},
            {"project": "foreign"},
            {"script_name": "example"},
            {"cleaned": True},
            {"shared_scope": True},
            {"read_contract": {"kind": "closed"}},
        ]
    ):
        persist(
            e, first | {"task_id": f"{100 + i:032x}", "task": "hidden label"} | attrs
        )
    persist(e, first | {"status": "FAILED", "reason": "error"})
    requests = []

    async def device(inputs):
        requests.append(inputs)
        return [vector()] * len(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=device),
    ):
        live = deepcopy(t)
        await sp.enrich(e, t, live, pin, p)
        assert [x["text"] for x in requests[0]] == ["check motor", "inspect engine"]
        assert live["related_reads"][0]["source"] == "NPU"
        sp.check(e, t)
        assert t["related_reads"][0]["source"] == "CACHE"
        assert len(requests) == 1
        assert t["related_reads"][0]["task_id"] == first["task_id"]


@run
async def test_changed_after_dispatch_never_publishes(e):
    t, prior, pin, p = await snapshot(e)
    live = deepcopy(t)

    async def change(inputs):
        persist(e, prior | {"local_only": True})
        return [vector()] * len(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=change),
    ):
        with pytest.raises(ValueError, match="candidate changed"):
            await sp.enrich(e, t, live, pin, p)
        assert not e.query_vectors and "related_reads" not in live


@run
async def test_candidate_revoked_in_queue(e):
    t, prior, pin, p = await snapshot(e)
    live = deepcopy(t)

    async def wait(*args, guard, **kwargs):
        persist(e, prior | {"cleaned": True})
        await guard()
        raise AssertionError("must not dispatch")

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "leased_embed", side_effect=wait),
    ):
        with pytest.raises(ValueError, match="candidate changed"):
            await sp.enrich(e, t, live, pin, p)
        assert "related_reads" not in live


@run
async def test_takeover_and_cancel(e):
    t, _, pin, p = await snapshot(e)
    live = deepcopy(t)

    async def change(inputs):
        live["owner"] = "codex"
        return [vector()] * len(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=change),
    ):
        with pytest.raises(ValueError, match="attempt changed"):
            await sp.enrich(e, t, live, pin, p)
        assert "related_reads" not in live
        e.signal(t["task_id"], "cancel")
        with pytest.raises(ValueError, match="attempt ended"):
            await sp.enrich(e, t, deepcopy(t), pin, p)
    assert e.get(t["task_id"]) == t


@run
async def test_revoke_after_connect_prevents_socket_write(e):
    import struct
    from unittest.mock import AsyncMock, Mock

    t, prior, pin, p = await snapshot(e)
    writer = Mock()
    writer.wait_closed = AsyncMock()
    writer.get_extra_info.return_value.getsockopt.return_value = struct.pack(
        "3i", 1, 0, 0
    )

    async def connected(*args, **kwargs):
        persist(e, prior | {"local_only": True})
        return None, writer

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(asyncio, "open_unix_connection", side_effect=connected),
        pytest.raises(ValueError, match="candidate changed"),
    ):
        await sp.enrich(e, t, deepcopy(t), pin, p)
    writer.write.assert_not_called()
    writer.close.assert_called_once()
    assert not e.query_vectors


@run
async def test_snapshot_hides_changed_feedback_and_attempt(e):
    t, prior, _, _ = await snapshot(e)
    t["task"] = prior["task"]
    persist(e, t)
    sp.check(e, t)
    persist(e, t)
    assert (
        sp.project_views(e, center.view)[0]["related_reads"][0]["classification"]
        == "POSSIBLE_DUPLICATE"
    )
    persist(e, prior | {"feedback": ["request"]})
    assert sp.project_views(e, center.view)[1]["related_reads"] == []
    persist(e, prior)
    persist(e, t | {"attempts": t["attempts"] + [{}]})
    assert sp.project_views(e, center.view)[0]["related_reads"] == []


@run
async def test_deny_while_snapshot_in_progress(e):
    import threading

    from worker import cloud, monitor_history

    from .test_monitor_history import paired
    from .test_supervision import inherit

    opt_in(e)
    ready = threading.Event()
    release = threading.Event()
    render = monitor_history.render

    def slow(*args):
        result = render(*args)
        assert args[-1].get("demo")
        ready.set()
        assert release.wait(5)
        return result

    with patch.object(cloud, "home", return_value=e.cwd.parent):
        inherit(e)
        async with paired(e, center.app_for(e), "read") as c:
            with patch.object(monitor_history, "render", slow):
                request = asyncio.create_task(c.get("/api/monitor"))
                try:
                    assert await asyncio.to_thread(ready.wait, 3)
                    (e.root / ("deny-" + sp.admin.identity(e.cwd))).touch()
                finally:
                    release.set()
                response = await request
                assert response.status_code == 409 and b"tasks" not in response.content


@run
async def test_shared_task_paths_and_chat_scope(e):
    t, prior, _, _ = await snapshot(e)
    t.update(shared_scope=True, chat_ref="current", paths=["app.py"])
    prior.update(shared_scope=True, chat_ref="other", paths=["app.py"])
    assert not sp.compatible(t, prior)
    prior.update(chat_ref="current")
    assert sp.compatible(t, prior)
    prior.update(paths=["test_app.py"])
    assert not sp.compatible(t, prior)


@run
async def test_preflight_hints_not_carried_across_revocation(e):
    t, prior, pin, p = await snapshot(e)
    t["task"] = prior["task"]
    persist(e, t)
    sp.check(e, t)
    live = deepcopy(t)
    assert live["related_reads"][0]["task_id"] == prior["task_id"]
    persist(e, prior | {"local_only": True})
    persist(e, prior | {"task_id": "b" * 32, "task": "another title"})

    async def device(inputs):
        return [vector()] * len(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=device),
    ):
        await sp.enrich(e, t, live, pin, p)
    assert [r["task_id"] for r in live["related_reads"]] == ["b" * 32]

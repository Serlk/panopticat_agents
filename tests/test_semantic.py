"""Public programming fixtures, no training or production sources."""

from unittest.mock import patch

import pytest

from worker import embedding_profiles as ep
from worker import lab_workloads, local_order, memory, profiles, server
from worker import semantic as sem

from .test_memory import fake, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def test_policy():
    p = profiles.parse(
        'schema_version=1\nproject_id="demo"\n[embedding_profiles]\nsearch="architecture"',
        "demo",
    )
    assert ep.resolve(p, "search", "stack").id == "architecture"
    assert ep.resolve(p, "search", override="source-code").id == "source-code"
    assert ep.resolve(p, "context", "ValueException").id == "stack-trace"
    with pytest.raises(ValueError):
        ep.resolve(p, "context", override="assembly")
    with pytest.raises(ValueError):
        profiles.parse(
            'schema_version=1\nproject_id="demo"\n[embedding_profiles]\nsearch="binary-analysis"',
            "demo",
        )
    assert len(ep.CATALOG) == 20
    assert ep.digest(ep.MANIFEST | {"pooling": "different"}) != ep.SPACE


@host
@run
async def test_cache_scope(e):
    setup(e)

    pin, _, git, _ = memory.scope(e, "demo", False)
    tip = memory.head(git)

    async def request(pid="demo", rev=tip, scope="local", profile=None):
        return await memory.cached_embed(
            e,
            pid,
            pin,
            rev,
            "private query",
            [{"task": "document", "text": "label"}] * 2,
            scope=scope,
            profile=profile,
        )

    with patch.object(memory, "embed", side_effect=fake) as mock:
        blobs, hit = await request()
        assert len(blobs) == 3 and len(mock.await_args.args[0]) == 2 and not hit
        assert (await request())[1]
        assert not (await request(scope="mcp"))[1]
        with pytest.raises(ValueError):
            await request(pid="other")
        with pytest.raises(ValueError):
            await request(rev="2")
        assert not (await request(profile=ep.CATALOG["documentation"]))[1]
        assert mock.await_count == 3
        assert "private query" not in repr(e.query_vectors) + repr(e.events())
        for k, (stamp, v) in list(e.query_vectors.items()):
            e.query_vectors[k] = (0, v)
        assert not (await request())[1]


@host
@run
async def test_advisory(e):
    setup(e)

    async def inspect(op, **kw):
        return await sem.inspect(e, "demo", sem.Inspect(action=op, **kw))

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake),
    ):
        m = await inspect(
            "skills", query="write tests", agent="kimi", category="testing"
        )
        assert "write-tests" in m["policy_selected"] and m["advisory_only"]
        assert not any(i["name"].startswith("kimi-") for i in m["recommendations"])
        t = await inspect("tasks", query="Проверить давление")
        assert t["recommendations"][0]["classification"] == "RELATED_TASK"
        assert t["profile"] == "task-similarity"
        override = await inspect(
            "tasks", query="Проверить давление", profile="research"
        )
        assert override["profile"] == "research"
        with pytest.raises(ValueError):
            await inspect("skills", query="read", profile="assembly")
        assert not e.all()
        info = await inspect("status")
        assert info["cache"] and info["space"] == ep.SPACE
        answer = await inspect("explain", query="tire_pressure")
        assert answer["embedding"]["profile"] == "source-code"
        assert answer["untrusted_matches"][0]["evidence"]["lexical"] > 0
        assert "vectors" not in repr(answer["embedding"])
        with pytest.raises(ValueError):
            await sem.inspect(e, "other", sem.Inspect())
        with pytest.raises(ValueError):
            await sem.inspect(
                e,
                "demo",
                sem.Inspect(action="skills", agent="kimi", query="test"),
                client=True,
            )
        client = server.build(e)
        result = await client.call_tool("semantic_inspect", {"action": "profiles"})
        assert "generic" in result[1]["profiles"]


@run
async def test_priority_and_scope(e):
    import asyncio

    from worker import lab_workloads
    from worker import semantic_queue as queue

    row = {"text": "same", "task": "query"}
    entered, go = asyncio.Event(), asyncio.Event()
    calls = []

    async def work(rows):
        calls.append([r["text"] for r in rows])
        if len(calls) == 1:
            entered.set()
            await go.wait()
        return [r["text"] for r in rows]

    def enqueue(text, priority, scope):
        return asyncio.create_task(
            queue.execute(e, [row | {"text": text}], priority=priority, scope=scope)
        )

    with patch.object(memory, "embed", side_effect=work):
        head = enqueue("active", 1, "a")
        await entered.wait()
        index = enqueue("index", 2, "a")
        first = enqueue("same", 0, "a")
        duplicate = enqueue("same", 0, "a")
        other = enqueue("same", 0, "b")
        cancelled = enqueue("cancel", 1, "b")
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        with patch.object(queue, "LIMIT", 2), pytest.raises(lab_workloads.Busy):
            await queue.execute(e, [row])
        go.set()
        assert await asyncio.gather(head, index, first, duplicate, other) == [
            ["active"],
            ["index"],
            ["same"],
            ["same"],
            ["same"],
        ]
        assert calls == [["active"], ["same"], ["same"], ["index"]]
        assert not e.semantic_queue and not e.semantic_running


@run
async def test_batch_cancellation_and_dispatch_context(e):
    import asyncio
    import contextvars

    from worker import semantic_queue as queue

    entered = asyncio.Event()
    release = asyncio.Event()
    client = contextvars.ContextVar("client")
    seen = []

    async def guard():
        seen.append(client.get())

    async def work(rows):
        entered.set()
        await release.wait()
        # Exercise the native socket's last pre-write callback, too.
        if check := lab_workloads.DEVICE.get().get("before_send"):
            check()
        return [r["text"] for r in rows]

    def enqueue(text):
        client.set(text)
        return asyncio.create_task(
            queue.execute(
                e, [{"task": "query", "text": text}], scope="same", guard=guard
            )
        )

    with patch.object(memory, "embed", side_effect=work):
        first = enqueue("leader")
        other = enqueue("follower")
        await entered.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await other == ["follower"]
        assert seen == ["leader", "follower"]
        assert not e.semantic_queue


@host
@run
async def test_scope_revoked_while_waiting(e):
    import asyncio

    setup(e)
    entered, go = asyncio.Event(), asyncio.Event()

    async def work(rows):
        entered.set()
        await go.wait()
        return await fake(rows)

    pin, _, git, _ = memory.scope(e, "demo", False)
    with patch.object(memory, "embed", side_effect=work) as encoder:
        active = asyncio.create_task(
            memory.leased_embed(e, [{"task": "query", "text": "first"}])
        )
        await entered.wait()
        pending = asyncio.create_task(
            memory.cached_embed(
                e, "demo", pin, memory.head(git), "later", [], scope="panel"
            )
        )
        await asyncio.sleep(0)
        e.cfg.local_order = False
        go.set()
        await active
        with pytest.raises(ValueError):
            await pending
        assert encoder.call_count == 1 and not e.query_vectors


def test_preflight_is_not_training_permission(e):
    import time

    from worker import lab_backup
    from worker import lab_registry as reg
    from worker import lab_semantic as lab

    # Arithmetic identities only, no texts, model features or training samples.
    setup(e)

    def h(n):
        return f"{n:064x}"

    rows = [
        {
            "split": split,
            "kind": "query-triplet",
            "group": h(i),
            "anchor": h(i + 10),
            "positive": h(i + 20),
            "negative": h(i + 30),
        }
        for i, split in enumerate(("train", "validation", "test"))
    ]
    raw = b"\n".join(map(reg.encode, rows))
    meta = lab.Manifest(
        schema_version=1,
        project="demo",
        id="fixture",
        version=1,
        source_sha256=reg.sha(raw),
        origin="independent_owner",
        author="fixture",
        ownership="fixture",
        license="owner-grant",
        consent=True,
        independent=True,
        expires=int(time.time()) + 600,
        lineage=[h(80)],
        confidentiality="private",
        restrictions="local_only",
        retention="owner_managed",
        format="embedding-digests-v1",
        purposes=["train", "evaluate"],
        privacy_reviewed=True,
        split_reviewed=True,
        related_sources_grouped=True,
        rights_verified=True,
        negatives_verified=True,
        domain="fixture",
        model_sha256=h(81),
        tokenizer_sha256=h(82),
    )
    assert not lab.record(e, meta, raw)["training_authorized"]
    assert lab_backup.verify(e) == 1
    assert not reg.entries(e, reg.scope(e, "demo"), "dataset")
    for update in (
        {"author": "openai"},
        {"independent": False},
        {"privacy_reviewed": False},
        {"negatives_verified": False},
        {"expires": 1},
        {"rights_verified": False},
    ):
        with pytest.raises(ValueError):
            lab.validate(meta.model_copy(update=update), raw)
    for edit in (
        {"group": h(0)},
        {"anchor": h(0)},
        {"negative": h(21)},
        {"negative": None},
        {"split": "train"},
    ):
        changed = b"\n".join(map(reg.encode, [rows[0], rows[1] | edit, rows[2]]))
        with pytest.raises(ValueError):
            lab.validate(
                meta.model_copy(update={"source_sha256": reg.sha(changed)}), changed
            )


def test_prototypes_and_duplicate_ranks():
    from worker.lab_metrics import average_precision

    assert (
        sem.label_category("abc", "testing", [0.8, 0.7, 0.5, 0.5, 0.5, 0.2])[
            "suggestion"
        ]
        == "testing"
    )
    assert (
        sem.label_category("abc", "testing", [0.8, 0.79, 0.5, 0.5, 0.5, 0.2])["method"]
        == "UNKNOWN"
    )
    assert average_precision({"a": 1, "b": 1}, ["a", "a", "b"], 3) == pytest.approx(
        (1 + 2 / 3) / 2
    )


@host
@run
async def test_auth_semantic(e):
    import httpx
    from fastapi import FastAPI

    from worker.center import ORIGIN, Access

    setup(e)
    access = Access()
    app = FastAPI()
    sem.mount(app, e, access, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        url = "/api/semantic/demo"
        assert (await client.post(url, json={})).status_code == 401
        for role in ["read", "control"]:
            sid = access.new()
            access.pair({"code": access.sessions[sid]["code"], "role": role})
            client.cookies.set("pc_session", sid)
            headers = {"X-CSRF": access.sessions[sid]["csrf"]}
            assert (await client.post(url, json={})).status_code == 403
            assert (await client.post(url, json={}, headers=headers)).status_code == (
                200 if role == "control" else 403
            )
        assert (
            await client.post(url, json={"action": "train"}, headers=headers)
        ).status_code == 422
        assert (
            await client.post("/api/semantic/foreign", json={}, headers=headers)
        ).status_code == 409


@host
@run
async def test_history_is_evidence_only(e):
    import time

    from worker import supervision

    from .test_experience import persist, synthetic_analysis

    setup(e)
    t = synthetic_analysis(e, task="inspect fault")
    t["operator_rating"] = {
        "stamp": supervision.stamp(t),
        "value": 1,
        "at": time.time() - 1,
    }
    persist(e, t)

    async def evidence():
        with patch.object(local_order, "present", return_value=False):
            report = await sem.inspect(
                e, "demo", sem.Inspect(action="tasks", query="inspect fault")
            )
        assert "sensitive model prose" not in repr(report)
        return report["recommendations"][0]

    assert (await evidence())["evidence"]["status"] == "ANALYSIS_ACCEPTED"
    t["operator_rating"]["value"] = -1
    persist(e, t)
    assert (await evidence())["evidence"]["type"] == "negative"
    t["summary"] = "different"
    persist(e, t)
    assert (await evidence())["evidence"] is None
    assert e.get(t["task_id"])["status"] == "COMPLETED"


@host
@run
async def test_cancel_before_shadow_dispatch(e):
    import asyncio

    from .test_experience import persist, synthetic_analysis

    setup(e)
    t = synthetic_analysis(
        e,
        task="inspect",
        status="RUNNING",
        category="testing",
        static_read=False,
        profile={"required_skills": []},
    )
    persist(e, t)
    pin, p, git, _ = memory.scope(e, "demo", False)
    started, release = asyncio.Event(), asyncio.Event()

    async def wait(rows):
        started.set()
        await release.wait()
        return await fake(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=wait) as enc,
        patch.object(sem.routing, "changed", return_value=False),
        patch.object(e.providers, "data_allowed", return_value=True),
    ):
        blocker = asyncio.create_task(
            memory.leased_embed(e, [{"task": "query", "text": "blocker"}])
        )
        await started.wait()
        check = asyncio.create_task(
            sem.match(
                e,
                "demo",
                p,
                pin,
                memory.head(git),
                sem.Inspect(
                    action="skills", query="check", category="testing", agent="kimi"
                ),
                False,
                t,
            )
        )
        await asyncio.sleep(0.01)
        e.signal(t["task_id"], "cancel")
        release.set()
        await blocker
        with pytest.raises(ValueError):
            await check
        assert enc.call_count == 1 and "SKILL_MATCH_COMPLETED" not in repr(e.events())


@host
@run
async def test_same_width_incompatible_model_preserves_old_index(e):
    from worker import atlas, vector_map

    setup(e)
    await atlas.refresh(e, "demo")
    req = memory.Search(query="tire_pressure")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake),
    ):
        assert (await memory.search(e, "demo", req))["mode"] == "NPU"
    saved = [tuple(r) for r in e.db.execute("SELECT * FROM memory_vectors")]
    assert saved
    e.db.execute("UPDATE embedding_spaces SET encoder='another-256-wide-model'")
    ep.bind_legacy(e.db)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=AssertionError),
    ):
        assert (await memory.search(e, "demo", req))["mode"] == "TEXT"
        assert not await atlas.fill(e, "demo")
        assert (await vector_map.view(e, "demo", ""))["status"] == "DISABLED"
        assert not ep.compatible(e)
    assert saved == [tuple(r) for r in e.db.execute("SELECT * FROM memory_vectors")]
    e.db.execute("UPDATE embedding_spaces SET encoder=?", (ep.SPACE,))
    assert ep.compatible(e)


@run
async def test_backend_contract(e):
    from worker import lab_workloads
    from worker import semantic_backends as back

    backend = back.ENCODER
    item = {"task": "query", "text": "lookup"}
    with patch.object(local_order, "exchange") as service:
        with pytest.raises(ValueError):
            await backend.embed_batch([item], space=ep.SPACE)

        async def submit(rows):
            return await backend.embed_batch(rows, space=ep.SPACE)

        for entries in [
            [item] * 33,
            [item | {"task": "instruction"}],
            [item | {"text": "x" * 321}],
        ]:
            with pytest.raises(ValueError):
                await lab_workloads.accelerated(e, submit, entries)
        service.assert_not_called()
        assert backend.capabilities()["explicit_load"] == "UNSUPPORTED"


def test_invalid_reranker_cannot_add_evidence():
    from worker import semantic_backends as back

    class Extra:
        name = "invalid"

        def select(self, *args):
            return [1, 0]

    rows = [{"text": "test widget"}, {"text": "unrelated"}]
    parsed = memory.terms("test widget")
    kept, info = back.rerank(rows, [0], parsed, {}, backend=Extra())
    assert kept == [0] and info["backend"] == "fallback:evidence-v1"

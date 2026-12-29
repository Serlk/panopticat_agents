"""Throwaway arithmetic checks only. No prompts, live hardware or external models."""

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from worker import lab_jobs, lab_release, lab_requests, local_order, memory, rag_shadow
from worker import lab_registry as reg
from worker import rag_compare as rc
from worker.center import ORIGIN, app_for

from .lab_inference_pilot import signed_fixture
from .test_lab_registry import manifest
from .test_memory import vector
from .test_rag_compare import fake, init
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

URL = "/api/index/demo/compare"


def sample(op):
    return rc.Comparison(
        **op.model_dump(), confirmed=True, owner_judgments=True, rerank_digest="0" * 64
    )


async def active(e, op):
    # Pure arithmetic polarity fixture for the signed seven-input interface.
    # No real observations or model-produced labels. Only the test store is used.
    contract = rag_shadow.benchmark(op.revision)
    for name, groups, rights in (
        ("arithmetic", ["train", "validation", "test"], ["train", "evaluate", "serve"]),
        ("control", ["test"] * 30, ["evaluate"]),
    ):
        raw = b"\n".join(
            reg.encode(
                {
                    "split": split,
                    "group": name + str(i),
                    "x": [1, 1, 1, 1 + (i + len(groups)) / 100, 1, sign * 0.5, 0],
                    "y": int(sign < 0),
                }
            )
            for i, split in enumerate(groups)
            for sign in (-1, 1)
        )
        data = reg.ingest(
            e,
            manifest(
                raw, id=name, method="rerank", benchmark=contract, purposes=rights
            ),
            raw,
        )
        if name == "arithmetic":
            job = lab_jobs.launch(
                e,
                "demo",
                lab_jobs.Start(
                    action="start",
                    dataset=name,
                    version=1,
                    digest=data["digest"],
                    method="rerank",
                    epochs=2,
                    seed=5,
                    confirmed=True,
                    request_id="7" * 32,
                ),
            )
            await e.live[job]
    assert lab_release.evaluate(e, "demo", job, "control", 1)["status"] == "PASSED"
    directory, model = await signed_fixture(e, e.root.parent, task=job)
    op.rerank_digest = model["digest"]
    return directory, model


def test_features_and_ties():
    contract = rag_shadow.benchmark("a" * 40)
    raw = rag_shadow.shortlist(
        [
            {"evidence": {"lexical": None, "cosine": 0.5}, "suggestion": True},
            {"evidence": {"lexical": 0, "cosine": None}},
        ],
        True,
        contract,
    )
    req = lab_requests.Request("rerank", raw)
    assert req.rows == [[1, 1, 0, 0, 1, 0.5, 1], [1, 1, 1, 0, 0, 0, 0]]
    assert rag_shadow.order([0.5, 0.5, 0.7]) == [2, 0, 1]
    assert (
        rag_shadow.ranking([{"path": "p"}] * 2, [0, 1]).ids
        == [memory.sha("p")[:48]] * 2
    )


@host
@run
async def test_real_signed_replay(e):
    op = sample(await init(e))
    directory, model = await active(e, op)
    op.cases.append(rc.Question(query="absent", no_answer=True, relevance={}))
    async with (
        httpx.AsyncClient(
            base_url=ORIGIN,
            headers={"origin": ORIGIN},
            transport=httpx.ASGITransport(app=app_for(e)),
        ) as client,
    ):
        with (
            patch.object(lab_release, "PUBLIC", directory),
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=fake),
            patch.object(memory.sources, "pinned", side_effect=AssertionError),
            patch.object(memory, "observations", side_effect=AssertionError),
            patch.object(memory, "cached_embed", side_effect=AssertionError),
        ):
            for role in ("read", "control"):
                client.cookies.clear()
                code = (await client.post("/api/session", json={})).json()["code"]
                e.pair({"role": role, "code": code})
                assert (await client.post(URL, json=op.model_dump())).status_code == 403
                client.headers["x-csrf"] = (
                    await client.post("/api/session", json={})
                ).json()["csrf"] or "no-control"
                if role == "read":
                    assert (
                        await client.post(URL, json=op.model_dump())
                    ).status_code == 403
            status = await client.post("/api/semantic/demo", json={"action": "status"})
            assert status.json()["rerank_digest"] == model["digest"]
            report, _ = await rag_shadow.compare(e, "demo", op, lambda: None)
            response = await client.post(URL, json=op.model_dump())
            assert response.is_success
            other = response.json()
            assert report["ranking_digest"] == other["ranking_digest"]
            assert (
                other["snapshot"] == report["snapshot"]
                and other["model_digest"] == model["digest"]
            )
            assert report["baseline"]["scores"]["mrr"] == 1
            assert (
                report["search_ms"]["samples"] == 3
                and report["prediction_ms"]["samples"] > 0
            )
            assert (
                "wait_retry" not in response.text and "timing.py" not in response.text
            )
            assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
            assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
            events = [
                x for x in e.events() if x["event_type"] == "MODEL_EVALUATION_COMPLETED"
            ]
            assert rag_shadow.PROTOCOL in json.dumps(
                events
            ) and "timing.py" not in json.dumps(events)
            with patch.object(local_order, "present", return_value=False):
                assert (await client.post(URL, json=op.model_dump())).status_code == 409
            with patch.object(
                rag_shadow,
                "benchmark",
                return_value=report["benchmark"] | {"features_sha256": "a" * 64},
            ):
                assert (await client.post(URL, json=op.model_dump())).status_code == 409
            for override in (
                {"archive": True},
                {"rerank_digest": "0" * 64},
                {"confirmed": False},
                {"context_budget": 200},
                {"epoch": 13},
                {"owner_judgments": False},
            ):
                assert (
                    await client.post(URL, json=op.model_dump() | override)
                ).status_code == 409
            check = model["evaluation"]
            original = rag_shadow.verify_model

            def withdraw(*args):
                original(*args)
                from worker.store import Store

                writer = Store(e.cfg, existing=True)
                try:
                    reg.revoke(
                        writer,
                        "demo",
                        check["dataset"],
                        check["version"],
                        check["digest"],
                    )
                finally:
                    writer.db.close()

            with patch.object(rag_shadow, "verify_model", withdraw):
                assert (await client.post(URL, json=op.model_dump())).status_code == 409
            assert events == [
                x for x in e.events() if x["event_type"] == "MODEL_EVALUATION_COMPLETED"
            ]


@host
@run
async def test_no_model_or_wrong_project(e):
    op = sample(await init(e))
    with patch.object(memory, "embed", new=AsyncMock()) as calls:
        for pid in ("demo", "elsewhere"):
            with pytest.raises(ValueError):
                await rag_shadow.compare(e, pid, op, lambda: None)
        calls.assert_not_awaited()


@host
@run
async def test_cache_drift(e):
    op = sample(await init(e))
    directory, _ = await active(e, op)
    with (
        patch.object(lab_release, "PUBLIC", directory),
        patch.object(local_order, "present", return_value=True),
    ):
        before, _ = rag_shadow.memory_snapshot(e.root, "demo")
        e.db.execute(
            "INSERT INTO memory_vectors VALUES(?,?,?)",
            ("elsewhere", "b" * 64, vector()),
        )
        assert rag_shadow.memory_snapshot(e.root, "demo")[0] == before

        async def change(inputs):
            e.db.execute(
                "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?)",
                ("demo", "a" * 64, vector()),
            )
            return await fake(inputs)

        with (
            patch.object(memory, "embed", change),
            pytest.raises(ValueError, match="cache changed"),
        ):
            await rag_shadow.compare(e, "demo", op, lambda: None)
        assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()

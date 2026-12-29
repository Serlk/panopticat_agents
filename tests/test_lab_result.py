"""One exact event per assessment. Only disposable history, test grants and peers."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

from worker import (
    adapter_trial,
    lab_lora_env,
    lab_paired,
    lab_result,
    memory,
    rag_shadow,
)
from worker import lab_registry as reg

from . import test_adapter_trial as adapter
from . import test_classifier_trial as classifier
from . import test_rag_rerank_trial as rerank
from . import test_rag_trial as atlas
from . import test_skill_trial as skills
from .lab_inference_pilot import signed_fixture
from .test_lab_hypothesis import quality
from .test_lab_paired import another
from .test_rag_reports import client, pair
from .test_strata_pair import Peer, operation, submit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

PATH = "/api/lab/demo/evaluation"
HISTORY = "/api/lab/demo/experience"


async def visible(c, kind):
    page = await c.get(HISTORY)
    assert page.status_code == 200
    entries = [
        r
        for r in page.json()["timeline"]
        if r["event"].startswith(f"LAB_{kind.upper()}_")
    ]
    assert entries and entries[0]["event"].endswith("_RECORDED")
    assert entries[0].get("evaluation") is True
    assert all("evaluation" not in row for row in entries[1:])
    return entries[0]


async def fetch(c, row):
    return await c.get(PATH, headers={"x-evaluation-reference": row["event_cursor"]})


async def read(e, row):
    count = e.db.total_changes
    data = await lab_result.read(e, "demo", row["event_cursor"])
    assert data["event"] == row["id"] and e.db.total_changes == count
    assert len(json.dumps(data)) < 1024
    return data


@host
@run
async def test_exact_strata_event_authority_and_ties(e):
    peer = Peer(e)
    await submit(e, peer, operation(e))
    e.db.execute(
        "UPDATE lab_history SET at=(SELECT max(at) FROM lab_history) WHERE kind='strata_pair'"
    )
    async with client(e) as c:
        assert (await c.get(PATH)).status_code == 401
        await pair(e, c, "control")
        row = await visible(c, "strata_pair")
        response = await fetch(c, row)
        assert response.status_code == 200
        data = response.json()
        assert data["samples"] == 1 and data["rows"][0] == {
            "metric": "first",
            "baseline": 1,
            "candidate": 1,
        }
        assert all(
            w not in response.text
            for w in ("hidden-oracle", "decisions.md", "SQLite", "binding", "question")
        )
        page = (await c.get(HISTORY)).json()
        started = next(
            v for v in page["timeline"] if v["event"] == "LAB_STRATA_PAIR_STARTED"
        )
        assert (await fetch(c, started)).status_code == 409
        assert (await c.get(PATH)).status_code == 409
        assert (
            await fetch(c, dict(row, event_cursor=page["page_cursor"]))
        ).status_code == 409
        past = (await c.get(HISTORY, params={"cursor": started["event_cursor"]})).json()
        assert row["id"] not in [r["id"] for r in past["timeline"]]
        assert (
            await c.get(
                PATH.replace("demo", "missing"),
                headers={"x-evaluation-reference": row["event_cursor"]},
            )
        ).status_code == 409
        await pair(e, c, "read")
        assert (await fetch(c, row)).status_code == 403
        await pair(e, c, "control")
        e.cfg.allowed_projects["demo"].strata_readonly = False
        assert (await fetch(c, row)).status_code == 409
        assert peer.posts == 2


@host
@run
async def test_revoke_during_read(e):
    job, *_ = await classifier.classifier_fixture(e)
    plan = classifier.register(e, job)
    report = classifier.score(e, job, plan["digest"])
    async with client(e) as c:
        await pair(e, c, "control")
        row = await visible(c, "classifier_trial")
        data = await read(e, row)
        assert (
            data["verdict"] == report["status"] and data["samples"] == report["samples"]
        )
        assert data["rows"][0]["candidate"] == report["candidate"]["f1"]
        assert data["report"] == report["digest"]
        offload = lab_result.monitor_history.offload

        async def revoke(*args):
            result = await offload(*args)
            reg.revoke(e, "demo", "external", 1, report["test_digest"])
            return result

        with patch.object(lab_result.monitor_history, "offload", side_effect=revoke):
            assert (await fetch(c, row)).status_code == 409
        assert (await fetch(c, row)).status_code == 409 and e.experience_readers == 0


@host
@run
async def test_paired_plan_only_terminal_and_corruption(e):
    _, a = await signed_fixture(e, e.root.parent)
    req = await another(e, a["id"])
    report = lab_paired.record(e, "demo", req, quality)
    async with client(e) as c:
        await pair(e, c, "control")
        row = await visible(c, "paired_plan")
        data = await read(e, row)
        assert data["verdict"] == report["decision"]["verdict"]
        assert data["rows"][2]["baseline"] == report["a"]["p95_ms"]
        assert {
            row["metric"]: (row["baseline"], row["candidate"])
            for row in data["rows"][3:]
        } == {k: (v["a"], v["b"]) for k, v in report["secondary_scores"].items()}
        path = reg.path_for(
            e.root, reg.scope(e, "demo"), report["digest"], create=False
        )
        path.write_text("invalid-test-data")
        assert (await fetch(c, row)).status_code == 409


@host
@run
async def test_lost_and_backdated_evidence(e):
    peer = Peer(e)
    await submit(e, peer, operation(e))
    async with client(e) as c:
        await pair(e, c, "control")
        row = await visible(c, "strata_pair")
        with patch.object(e, "experience_readers", 2, create=True):
            assert (await fetch(c, row)).status_code == 409
        e.db.execute(
            "UPDATE lab_objects SET body=json_set(body,'$.result.receipt','edited') WHERE kind='strata_pair'"
        )
        assert (await fetch(c, row)).status_code == 409
        e.db.execute(
            "INSERT INTO lab_history(scope,kind,id,version,status,digest,at) SELECT scope,kind,id,version,status,digest,at FROM lab_history WHERE seq=?",
            (-row["id"],),
        )
        assert (await fetch(c, row)).status_code == 409


@host
@run
async def test_atlas_exact_report_and_policy(e):
    async with client(e) as c, atlas.patch_clients() as embed:
        data = await atlas.make(e, c)
        ready = (await atlas.send(c, data))["trial"]
        original = await atlas.send(c, atlas.action(data, ready))
        row = await visible(c, "atlas_trial")
        result = await read(e, row)
        assert (
            result["samples"] == original["positives"]
            and result["strategy"] == "guarded"
        )
        assert (
            result["rows"][0]["candidate"]
            == original["arms"]["guarded"]["scores"]["ndcg_at_k"]
        )
        assert embed.await_count == 1
        e.db.execute(
            "UPDATE lab_history SET at=? WHERE kind='atlas_evaluation'",
            (row["at"] + 1,),
        )
        assert (await fetch(c, row)).status_code == 409


@host
@run
async def test_rerank_does_not_run_on_open(e):
    async with rerank.setup(e) as (c, data, model, embed):
        ready = (await atlas.send(c, data))["trial"]
        report = await atlas.send(c, atlas.action(data, ready))
        seen = embed.await_count
        with patch.object(rag_shadow, "predict", side_effect=AssertionError):
            row = await visible(c, "atlas_trial")
            data = await read(e, row)
        assert (
            data["strategy"] == "rerank"
            and data["verdict"] == report["trial"]["verdict"]
        )
        assert embed.await_count == seen
        check = model["evaluation"]
        reg.revoke(e, "demo", check["dataset"], check["version"], check["digest"])
        assert (await fetch(c, row)).status_code == 409


@host
@run
async def test_skill_summary_scope(e):
    skills.setup(e)
    skills.update(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        sample = skills.sample(e)
        with patch.object(memory, "embed", side_effect=AssertionError):
            plan = await skills.request(c, sample)
            await skills.request(c, sample, plan)
            row = await visible(c, "skill_trial")
            data = await read(e, row)
        assert data["rows"][0] == {"metric": "exact", "baseline": 2, "candidate": 3}
        assert "pressure" not in json.dumps(data)
        e.cfg.allowed_projects["demo"].exclude.append("private")
        assert (await fetch(c, row)).status_code == 409
        assert not any(
            v.get("evaluation") for v in (await c.get(HISTORY)).json()["timeline"]
        )


@host
@adapter.sealed
def test_adapter_result(e):
    async def verify():
        job, d = await adapter.trained(e)
        meta, raw = adapter.control(d)
        entry = adapter_trial.register(e, "demo", job, meta, raw)
        saved = await adapter_trial.run(e, "demo", entry["digest"])
        async with client(e) as c:
            await pair(e, c, "control")
            row = await visible(c, "adapter_trial")
            result = await read(e, row)
            assert result["samples"] == saved["measurements"]["samples"]
            assert result["verdict"] == "INCONCLUSIVE"
            assert (
                result["rows"][0]["candidate"]
                == saved["measurements"]["candidate"]["exact"]
            )

    with patch.object(lab_lora_env, "RUNTIME", Path(os.environ["LAB_TEST_RUNTIME"])):
        asyncio.run(verify())


@host
@run
async def test_strata_no_sources(e):
    peer = Peer(e)
    await submit(e, peer, operation(e, query="unknownx"))
    async with client(e) as c:
        await pair(e, c, "control")
        info = await read(e, await visible(c, "strata_pair"))
        assert info["strategy"] == "miss" and info["rows"] == []
        assert not peer.endpoints


@host
@run
async def test_classifier_cannot_borrow_earlier_verdict(e):
    job, *_ = await classifier.classifier_fixture(e)
    ready = classifier.register(e, job)
    classifier.score(e, job, ready["digest"])
    async with client(e) as c:
        await pair(e, c, "control")
        row = await visible(c, "classifier_trial")
        assert (await fetch(c, row)).status_code == 200
        # A detached publication may still have the original digest. It must
        # belong to this exact execution interval, even with a tied timestamp.
        e.db.execute("""UPDATE lab_history SET seq=-1 WHERE kind='comparison'""")
        assert (await fetch(c, row)).status_code == 409


@host
@run
async def test_two_genuine_classifier_results_are_not_interchangeable(e):
    first, *_ = await classifier.classifier_fixture(e)
    a = classifier.register(e, first)
    older = classifier.score(e, first, a["digest"])
    second = (await another(e, first)).candidate
    classifier.independent(e, "other-control", 1)
    b = classifier.register(e, second, "other-control")
    classifier.release.evaluate(e, "demo", second, "other-control", 1, plan=b["digest"])
    async with client(e) as c:
        await pair(e, c, "control")
        page = (await c.get(HISTORY)).json()
        rows = [
            v for v in page["timeline"] if v["event"] == "LAB_CLASSIFIER_TRIAL_RECORDED"
        ]
        assert len(rows) == 2
        for row in rows:
            assert (await fetch(c, row)).status_code == 200
        e.db.execute(
            """UPDATE lab_objects SET body=json_set(body,'$.result.id',?,'$.result.digest',?)
          WHERE kind='classifier_trial' AND id=?""",
            (older["id"], older["digest"], b["id"]),
        )
        assert (await fetch(c, rows[0])).status_code == 409
        assert (await fetch(c, rows[1])).status_code == 200

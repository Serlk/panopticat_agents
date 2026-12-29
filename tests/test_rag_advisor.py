"""No real provider, subscription, user query or repository is used."""

import asyncio
import json
import time
from unittest.mock import patch

import pytest
from worker import (
    briefing,
    memory,
    server,
)
from worker import query_stats as meter
from worker import rag_advisor as advisor
from worker.engine import Engine, Job

from .test_local_order import setup
from .test_providers import configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

SPEC = {k: "Измерить время и проверить полноту ссылок" for k in advisor.FIELDS}
SECRET = "Сколько деталей у тестовой машины ZYX123"


def prepare(e, action=None):
    c, k = setup(e, action)
    e.daemon = True
    e.cfg.codex_supervision = True
    e.cfg.rag_advisor_until = int(time.time()) + 86400
    return c, k


def seed(e, *, surface="panel", local=False, n=6, s=1.5, q=SECRET):
    for _ in range(n):
        meter.record(
            e,
            "demo",
            surface,
            "search",
            q,
            {
                "mode": "BUSY",
                "untrusted_matches": [],
                "answer": {"status": "INSUFFICIENT"},
            },
            time.monotonic() - s,
            local=local,
        )


@run
async def test_real_queue_zero_access_and_recovery(e):
    async def inspect(cfg, folder, prompt, sid, execute):
        assert cfg._titles_only and not sid and cfg.task_timeout <= 90
        assert SECRET not in prompt and "app.py" not in prompt and "demo" not in prompt
        data = json.loads(prompt.split("Data: ")[1])
        assert data["family"] == "count" and data["repeats"] == 5 and data["n"] == 6
        with pytest.raises(ValueError, match="metadata only"):
            await execute("pwd")
        return None, SPEC | {"_usage": {"input_tokens": 88, "output_tokens": 22}}, 45

    c, k = prepare(e, inspect)
    seed(e)
    advisor.tick(e)
    assert e.rag_state == "QUEUED"
    await asyncio.gather(*e.live.values())
    t = e.all()[0]
    assert t["status"] == "COMPLETED", t.get("reason")
    assert len(c.calls) == 1 and not k.calls
    assert t["rag_spec"] == SPEC and not t.get("changed") and not t.get("authors")
    assert not e.folder(t["task_id"]).joinpath("app.py").exists()
    report = advisor.dashboard(e)["reports"][0]
    assert (
        report["tokens"] == 110
        and report["attempts"] == report["complete_attempts"] == 1
    )
    partial = e.get(t["task_id"])
    partial["attempts"][0]["usage_incomplete"] = True
    assert advisor.dashboard(e, history=[partial])["reports"][0]["tokens"] is None
    with pytest.raises(ValueError):
        e.feedback(t["task_id"], "again", resume=True)
    again = Engine(e.cfg, e.cwd)
    again.daemon = True
    configure(again, c, k)
    advisor.tick(again)
    assert again.rag_state == "COOLDOWN"
    assert advisor.schedule(again, time.time() + 90000) == "OFF"
    assert len(again.all()) == 1
    assert (
        again.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='RAG_OPTIMIZATION_READY'"
        ).fetchone()[0]
        == 1
    )
    assert len(meter.rows(again)) == 1 and meter.rows(again)[0]["n"] == 6
    assert SECRET not in json.dumps(again.all(), ensure_ascii=False)
    assert SECRET not in str(list(again.db.iterdump()))


@run
async def test_strict_scope_and_minimum(e):
    c, k = prepare(e)
    seed(e, n=4)
    seed(e, local=True)
    seed(e, surface="worker", local=True)
    assert advisor.schedule(e, time.time()) == "OBSERVING"
    seed(e, n=1)
    for attr in ("codex_included_only_confirmed", "agent_rag", "codex_supervision"):
        setattr(e.cfg, attr, False)
        assert advisor.schedule(e, time.time()) != "QUEUED"
        setattr(e.cfg, attr, True)
    with patch.object(e.providers, "quota", return_value=(5, [])):
        assert advisor.schedule(e, time.time()) == "RESTRICTED"
    e.providers.save("provider/codex", paused=True)
    assert advisor.schedule(e, time.time()) == "RESTRICTED"
    e.providers.save("provider/codex", paused=False)
    c.billing = "paid"
    assert advisor.schedule(e, time.time()) == "RESTRICTED"
    c.billing = "subscription"
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    assert advisor.schedule(e, time.time()) == "RESTRICTED"
    assert not c.calls and not k.calls and not e.all()
    with pytest.raises(ValueError):
        Job(
            project="demo",
            task="impersonate",
            criteria=["test"],
            rag_sample={},
            order_digest="rag-v1:1",
        )


@pytest.mark.parametrize("case", ["revoked", "extra", "invalid", "quota"])
def test_no_retry_no_fake_approval(e, case):
    asyncio.run(failure(e, case))


async def failure(e, case):
    async def action(*args):
        if case == "revoked":
            e.cfg.codex_supervision = False
        invalid = {"extra": {"approve": True}, "invalid": {"title": "<script>"}}
        return (
            None,
            SPEC
            | invalid.get(case, {})
            | {"_usage": {"input_tokens": 11, "output_tokens": 22}},
            10,
        )

    c, k = prepare(e, "quota" if case == "quota" else action)
    seed(e)
    advisor.tick(e)
    await asyncio.gather(*e.live.values())
    assert len(e.all()) == 1 and len(c.calls) == 1 and not k.calls
    t = e.all()[0]
    assert t["status"] == "FAILED" and "rag_spec" not in t
    if case != "quota":
        assert advisor.dashboard(e)["reports"][0]["tokens"] == 33
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type='RAG_OPTIMIZATION_READY'"
    ).fetchone()
    assert advisor.schedule(e, time.time()) != "QUEUED"


def test_no_topic_reconstruction_or_duplicate_after_restart(e):
    prepare(e)
    for _ in range(6):
        e.emit(
            "RAG_CONTEXT",
            source="memory",
            project="demo",
            at=time.time() - 60,
            payload={
                "duration_ms": 1000,
                "selected": 0,
                "surface": "mcp",
                "mode": "BUSY",
            },
        )
    e.emit(
        "RAG_CONTEXT",
        source="memory",
        project="demo",
        at=time.time() + 60,
        payload={"duration_ms": 1100, "selected": 0, "surface": "mcp", "mode": "BUSY"},
    )
    (row,) = meter.legacy(e)
    assert row["n"] == 6 and row["family"] == "legacy" and row["peak"] is None
    assert meter.rows(e) == []
    seed(e, n=2)
    seed(e, n=1, q="  " + SECRET.swapcase() + "  ")
    seed(e, n=1, q="Сколько всего поездов")
    (row,) = meter.rows(e)
    assert (row["n"], row["peak"], row["repeats"], row["insufficient"]) == (4, 3, 2, 4)
    assert "tag" not in row
    e.db.execute("UPDATE rag_patterns SET day=day-7")
    meter.prune(e)
    assert not e.db.execute("select 1 from rag_patterns").fetchone()


@run
async def test_mcp_fallback_counted_once(e):
    prepare(e)
    m = server.build(e)
    with (
        patch.object(briefing, "lookup", return_value={"untrusted_matches": []}),
        patch.object(
            memory, "search", return_value={"mode": "TEXT", "untrusted_matches": [{}]}
        ) as fallback,
    ):
        await m.call_tool(
            "memory_search", {"query": SECRET, "action": "context", "semantic": False}
        )
        fallback.assert_awaited_once()
    (row,) = meter.rows(e)
    assert row["surface"] == "mcp" and row["n"] == 1 and row["empty"] == 0
    with patch.object(briefing, "lookup", return_value={"untrusted_matches": []}):
        await m.call_tool(
            "memory_search", {"query": "a" * 16, "action": "anchors", "semantic": False}
        )
    item = next(r for r in meter.rows(e) if r["surface"] == "chat")
    assert item["peak"] is None and item["local"] == 1


@run
async def test_budget_bound_and_family_priority(e):
    c, k = prepare(e, "quota")
    seed(e, q="Список деталей", n=8)
    seed(e, q="Где инструмент", n=7)
    seed(e, q="Найди причину", n=100, local=True)
    seed(e, q="Сколько деталей", n=5)
    advisor.tick(e)
    await asyncio.gather(*e.live.values())
    first = e.all()[0]
    assert first["rag_sample"]["family"] == "list"
    assert first["rag_sample"]["n"] == 8 and len(c.calls) == 1
    now = time.time()
    e.cfg.rag_advisor_until = int(now) + 14 * meter.DAY
    with patch.object(
        advisor,
        "jobs",
        return_value=[first | {"created": now - i * meter.DAY} for i in [2, 3, 4]],
    ):
        assert advisor.schedule(e, now) == "LIMIT"
    with patch.object(advisor, "jobs", return_value=[first | {"created": now - 15}]):
        assert advisor.schedule(e, now) == "COOLDOWN"
    assert not k.calls and len(c.calls) == 1


def test_unknown_historical_metrics_and_separate_replay(e):
    prepare(e)
    sample = {
        "surface": "mcp",
        "family": "legacy",
        "n": 27,
        "ms": 12977,
        "empty": 2,
        "busy": 8,
        "cached": 2,
        "npu": 2,
        "limited": 0,
        "insufficient": 0,
        "peak": None,
        "repeats": 0,
        "end": int(time.time()),
    }
    job = {
        "project": "demo",
        "task_id": "synthetic",
        "status": "COMPLETED",
        "rag_spec": SPEC,
        "created": time.time(),
        "rag_sample": sample,
    }
    with patch.object(advisor, "current", return_value=sample):
        payload = json.loads(advisor.prompt(e, job).split("Data: ")[1])
    assert all(
        payload[k] is None for k in ("insufficient", "limited", "repeats", "peak")
    )
    assert sample["limited"] == 0 and payload["cached"] == 2
    panel = advisor.dashboard(e, history=[job, job | {"rag_sample": "legacy fixture"}])
    assert panel["used"] == 2 and len(panel["reports"]) == 1
    assert panel["cache_replay"] == advisor.dashboard(e, history=[])["cache_replay"]
    assert panel["cache_replay"]["runs"][0]["decision"] == "KEEP_CAPACITY"
    assert "cache_replay" not in panel["reports"][0]
    assert panel["reports"][0]["sample"]["limited"] is None
    assert sample["limited"] == 0
    assert panel["reports"][0]["spec"] == SPEC

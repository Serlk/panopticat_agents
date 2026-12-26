"""Offline fakes only. No NPU, account or model is touched by these tests."""

import asyncio
import json
import socket
from unittest.mock import AsyncMock, patch

import pytest
from worker import board
from worker import local_encoder as encoder
from worker import local_order as lo
from worker import order_fallback as fo
from worker.engine import Engine

from .test_order import add
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

OUTPUT = {"labels": ["tests", "tests"], "pairs": [[0, 1, 92]]}
PEAK = {"peak": 1000000000, **OUTPUT}


def setup(e, action=None):
    e.cfg.local_order = True
    e.cfg.local_order_codex_fallback = True
    e.cfg.codex_included_only_confirmed = True
    codex, kimi = Fake("codex", action), Fake("kimi")
    configure(e, codex, kimi)
    add(e, "Написать тесты")
    add(e, "Тесты для графа")
    return codex, kimi


@pytest.mark.parametrize(
    "bad",
    [
        {"peak": encoder.LIMIT + 1},
        {"peak": True},
        {"peak": 0},
        {"labels": ["unknown", None]},
        {"labels": ["docs"]},
        {"pairs": [[1, 2, 90]]},
        {"pairs": [[0, 0, 90]]},
        {"pairs": [[0, 1, 77]]},
        {"pairs": [[0, 1, 92]] * 2},
        {"approve": True},
    ],
)
def test_untrusted_output(bad):
    with pytest.raises(ValueError):
        lo.validate(PEAK | bad, 2)


def test_input_limits_and_labels():
    a, b = socket.socketpair()
    with a, b:
        for request in ([1], ["a\nb"], ["test"] * 65, ["abc"]):
            a.sendall(json.dumps(request).encode() + b"\n")
            if request == ["abc"]:
                assert encoder.receive(b) == request
            else:
                with pytest.raises(ValueError):
                    encoder.receive(b)
    anchors = [[int(i == k) for k in range(6)] for i in range(6) for _ in range(3)]
    result = encoder.classify(
        ["Test", "Unit test", "Docs"], [anchors[0], anchors[1], anchors[3]] + anchors
    )
    assert result == {"labels": ["tests", "tests", "docs"], "pairs": [[0, 1, 100]]}


@run
async def test_cache_isolation_and_invalidation(e):
    c, k = setup(e)
    other = e.root / "other"
    other.mkdir()
    pid = e.register(other, watch=True)
    before = list(e.db.execute("SELECT * FROM cards"))
    with (
        patch.object(lo, "present", return_value=True),
        patch.object(lo, "encode", new=AsyncMock(return_value=PEAK)) as enc,
    ):
        await lo.cycle(e)
        assert not e.all() and not c.calls and not k.calls
        assert list(e.db.execute("SELECT * FROM cards")) == before
        assert lo.report(e, "demo")["matches"][0]["score"] == 92
        assert "matches" not in lo.report(e, pid)
        assert (
            "Тесты" not in e.db.execute("SELECT result FROM local_order").fetchone()[0]
        )
        again = Engine(e.cfg, e.cwd)
        await lo.cycle(again)
        assert enc.await_count == 1 and lo.report(again, "demo")["source"] == "npu"
        x = board.lookup(e, lo.snapshot(e, "demo")[0][0][0])
        board.save(e, x | {"title": "Updated title"})
        assert "matches" not in lo.report(e, "demo")
        e.db.execute("UPDATE cards SET job_id='example' WHERE id=?", (x["task_id"],))
        assert lo.report(e, "demo")["count"] == 1


@run
async def test_stale_during_pass(e):
    setup(e)

    async def stale(titles):
        e.db.execute("UPDATE registry SET archived=1")
        return PEAK

    with (
        patch.object(lo, "present", return_value=True),
        patch.object(lo, "encode", stale),
    ):
        await lo.cycle(e)
        assert not lo.report(e, "demo")["count"] and not e.all()
        assert not e.db.execute("SELECT 1 FROM local_order").fetchone()


@run
async def test_off_pause_and_policy(e):
    c, k = setup(e)
    with (
        patch.object(lo, "present", return_value=False),
        patch.object(lo, "encode", new=AsyncMock()) as enc,
    ):
        for field in (
            "local_order",
            "local_order_codex_fallback",
            "codex_included_only_confirmed",
        ):
            setattr(e.cfg, field, False)
            await lo.cycle(e)
            setattr(e.cfg, field, True)
        with patch.object(e, "options", return_value={"paused": True}):
            await lo.cycle(e)
            assert lo.status(e)["state"] == "PAUSED"
        e.providers.save("provider/codex", paused=True)
        await lo.cycle(e)
        e.providers.save("provider/codex", paused=False)
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        await lo.cycle(e)
        assert not e.all() and not c.calls and not k.calls and not enc.await_count


@run
async def test_codex_fallback_recovery(e):
    async def inspect(cfg, folder, prompt, sid, execute):
        assert cfg._titles_only and "Написать тесты" in prompt
        assert "app.py" not in prompt and "workspace" not in prompt
        with pytest.raises(ValueError, match="metadata only"):
            await execute("pwd")
        return None, OUTPUT, 42

    c, k = setup(e, inspect)
    with (
        patch.object(lo, "present", return_value=True),
        patch.object(lo, "encode", new=AsyncMock(side_effect=TimeoutError)) as enc,
    ):
        await lo.cycle(e)
        await asyncio.gather(*e.live.values())
        t = e.all()[0]
        assert t["status"] == "COMPLETED", t.get("reason")
        assert "Написать тесты" not in json.dumps(t, ensure_ascii=False)
        assert not k.calls and len(c.calls) == 1
        report = lo.report(e, "demo")
        assert (
            report["source"] == "codex" and report["fallback"]["task"] == t["task_id"]
        )
        assert report["matches"][0]["score"] == 92 and "peak" not in report
        await lo.cycle(e)
        assert enc.await_count == 1
        with pytest.raises(ValueError):
            e.feedback(t["task_id"], "again", resume=True)
        again = Engine(e.cfg, e.cwd)
        configure(again, c, k)
        await lo.cycle(again)
        assert len(again.all()) == len(c.calls) == 1
        again.local_retry.clear()
        enc.side_effect = None
        enc.return_value = PEAK
        await lo.cycle(again)
        assert lo.report(again, "demo")["source"] == "npu" and len(c.calls) == 1


@run
async def test_no_chain_or_retry_on_quota(e):
    c, k = setup(e, "quota")
    with patch.object(lo, "present", return_value=False):
        await lo.cycle(e)
        await asyncio.gather(*e.live.values())
        await lo.cycle(e)
        assert e.all()[0]["status"] == "FAILED"
        assert not k.calls and len(c.calls) == 1 and len(e.all()) == 1
        assert "matches" not in lo.report(e, "demo")


@run
async def test_revoked_after_enqueue(e):
    c, k = setup(e)
    with patch.object(lo, "present", return_value=False):
        await lo.cycle(e)
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        await asyncio.gather(*e.live.values())
        assert not c.calls and not k.calls and not fo.allowed(e, "demo")


@run
async def test_strata_card_stays_local(e):
    c, k = setup(e)
    x = board.lookup(e, lo.snapshot(e, "demo")[0][0][0])
    board.save(e, x | {"owner": "strata"})
    with patch.object(lo, "present", return_value=False):
        await lo.cycle(e)
        assert not e.all() and not c.calls and not k.calls


@run
async def test_stale_codex_and_untrusted_output(e):
    async def malicious(cfg, folder, prompt, sid, execute):
        return None, OUTPUT | {"approve": True}, 1

    c, k = setup(e, malicious)
    with patch.object(lo, "present", return_value=False):
        await lo.cycle(e)
        await asyncio.gather(*e.live.values())
        assert len(c.calls) == 1 and not k.calls
        assert e.all()[0]["status"] == "FAILED"
        assert "matches" not in lo.report(e, "demo")


def test_no_workspace_bridge(e):
    from worker import adapters

    e.cfg._titles_only = True
    with patch.object(adapters, "codex_programs", return_value=("/codex", "/helper")):
        args = adapters.codex_carrier(e.cfg, "/tmp/test.sock")
    text = " ".join(args)
    assert "workspace" not in text and "bridge.py" not in text
    assert "--sandbox read-only" in text and 'forced_login_method="chatgpt"' in args


@run
async def test_busy_slot_and_recovery_before_dispatch(e):
    c, k = setup(e)
    with (
        patch.object(lo, "present", return_value=False),
        patch.object(e.providers, "choose", return_value=(None, "capacity")),
    ):
        await lo.cycle(e)
        await asyncio.gather(*e.live.values())
        assert e.all()[0]["status"] == "WAITING_FOR_PROVIDER"
    with (
        patch.object(lo, "present", return_value=True),
        patch.object(lo, "encode", new=AsyncMock(return_value=PEAK)),
    ):
        await lo.cycle(e)
        assert e.all()[0]["status"] == "CANCELLED" and not c.calls and not k.calls
        assert lo.report(e, "demo")["source"] == "npu"


@run
async def test_unavailable_project_and_budget(e):
    c, k = setup(e)
    with patch.object(lo, "present", return_value=False):
        with patch.object(
            e, "submit", side_effect=ValueError("not eligible")
        ) as refused:
            await lo.cycle(e)
            refused.assert_called_once()
        with patch.object(e.providers, "quota", return_value=(0, [])):
            await lo.cycle(e)
        assert not e.all() and not c.calls and not k.calls

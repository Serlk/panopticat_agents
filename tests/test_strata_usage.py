"""Local HTTP fixtures only. No live node, GPU, jobs or provider credentials."""

import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from worker import strata, strata_metrics, usage
from worker.runtime import Failure

from .test_displacement import read
from .test_lab_metrics import put
from .test_strata import DUMMY, answer, tool
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def receipt(reasoning=None, call=None, reason=None):
    value = answer(call)
    if reason:
        value["choices"][0]["finish_reason"] = reason
    value["usage"] = {"prompt_tokens": 10, "completion_tokens": 8}
    if reasoning is not None:
        value["usage"]["completion_tokens_details"] = {
            "reasoning_tokens": reasoning,
            "other": "private-trace",
        }
    return value


def fixture(e, *responses):
    sent = []

    def post(request):
        assert request.method == "POST"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=responses[len(sent) - 1])

    client = strata.Client(DUMMY, transport=httpx.MockTransport(post))
    client.guard = lambda: None
    client.attempt = Mock(peer=None)
    task = read(44, "strata")
    pending = usage.PendingMeter()
    chat = strata.MeteredChat(client, lambda raw: pending.strata_prefix(e, task, raw))

    def publish():
        pending.publish(e, task)
        return task["attempts"][0]

    return chat, sent, task, publish


@run
async def test_two_posts_length_stop_counts_once_and_excludes_text(e):
    chat, sent, task, publish = fixture(e, receipt(4, tool()), receipt(reason="length"))
    execute = AsyncMock(return_value={"output": "пример\n"})
    with pytest.raises(Failure, match="incomplete"):
        await strata.dialogue(chat, "private-query", execute, lambda: None, 2)
    a = publish()
    assert a["strata_metrics"]["posts"] == len(sent) == 2
    assert sent[-1]["messages"][-2]["content"] == "пример\n"
    assert usage.measurement(a) == (36, True)
    m = usage.attempt_view(a)["strata_metrics"]
    assert m["reasoning_reports"] == 1 and m["reasoning_tokens"] == 4
    assert m["replies"] == 2 and m["length_stops"] == 1
    assert m["pages"] == 1 and m["page_bytes"] == 13
    assert m["pending_bytes"] == m["pending_pages"] == 0
    assert m["budget_peak"] == max(
        len(json.dumps(body, ensure_ascii=False).encode())
        + 128 * (len(body["messages"]) + 2)
        for body in sent
    )
    assert a == publish()
    put(e, task)
    (row,) = usage.breakdown(e)
    assert row["strata_metrics"] == m
    assert row["input_tokens"] == 20 and row["output_tokens"] == 16
    for private in ("пример", "app.py", "private-query", "private-trace"):
        assert private not in json.dumps(row, ensure_ascii=False)


@run
async def test_budget_before_any_post_and_after_read(e):
    chat, sent, _, publish = fixture(e)
    with pytest.raises(Failure, match="context"):
        await strata.rank(chat, "ю" * 15000, lambda: None)
    a = publish()
    assert usage.measurement(a) == (None, False)
    m = a["strata_metrics"]
    assert m["posts"] == m["replies"] == len(sent) == 0
    assert m["budget_refusals"] == 1 and m["budget_peak"] > 27648
    assert "request_model" not in a
    chat, sent, _, publish = fixture(e, receipt(0, tool()))
    with pytest.raises(Failure, match="context"):
        await strata.dialogue(
            chat,
            "a" * 23000,
            AsyncMock(return_value={"output": "x" * 4096}),
            lambda: None,
            2,
        )
    a = publish()
    m = a["strata_metrics"]
    assert m["posts"] == m["replies"] == len(sent) == 1
    assert m["budget_refusals"] == m["pending_pages"] == 1
    assert m["pending_bytes"] == m["page_bytes"] == 4096
    assert m["reasoning_tokens"] == 0 and m["reasoning_reports"] == 1
    assert usage.measurement(a) == (18, True)


@run
async def test_blocked_second_post_keeps_pending_page(e):
    chat, sent, _, publish = fixture(e, receipt(None, tool()))

    async def execute(cmd):
        chat.client.before_send = AsyncMock(side_effect=Failure("mode_blocked"))
        return {"output": "x" * 4096}

    with pytest.raises(Failure, match="mode_blocked"):
        await strata.dialogue(chat, "x", execute, lambda: None, 2)
    a = publish()
    m = a["strata_metrics"]
    assert m["posts"] == m["replies"] == len(sent) == 1
    assert m["pending_pages"] == 1 and m["pending_bytes"] == 4096
    assert m["reasoning_tokens"] is None and m["budget_refusals"] == 0
    assert a["transport_usage"]["requests"] == 2
    assert usage.measurement(a) == (18, False)


@run
async def test_last_turn_tool_request_and_malformed_summary(e):
    chat, _, _, publish = fixture(e, receipt(2, tool()))
    with pytest.raises(Failure, match="incomplete"):
        await strata.dialogue(chat, "x", None, lambda: None, 1)
    m = publish()["strata_metrics"]
    assert m["final_tool_requests"] == 1 and m["length_stops"] == m["pages"] == 0
    bad = receipt(0)
    bad["choices"][0]["message"]["content"] = "not-json"
    chat, _, _, publish = fixture(e, bad)
    with pytest.raises((ValueError, Failure)):
        await strata.dialogue(chat, "x", None, lambda: None, 1)
    m = publish()["strata_metrics"]
    assert m["final_tool_requests"] == m["length_stops"] == 0 and m["replies"] == 1


@pytest.mark.parametrize("bad", [True, False, -1, 9, 1.0, "3", None, 10**18])
def test_unreported_or_invalid_reasoning_never_borrows_another_envelope(bad):
    m = strata_metrics.Metrics()
    m.reply(receipt(bad))
    assert m.counters()["reasoning_tokens"] is None
    m.reply(receipt(0))
    assert m.reasoning_tokens == 0 and m.reasoning_reports == 1


def test_typed_only_project_isolation_peak_and_legacy(e):
    forged = {"strata_metrics": {"path": "private"}}
    p = usage.PendingMeter()
    p.capture(forged)
    assert not p.raw
    tasks = [read(i, "strata") for i in range(10, 15)]
    for i, t in enumerate(tasks[:3]):
        m = strata_metrics.Metrics(budget_peak=300 + i)
        m.reply(receipt(i if i else None))
        usage.record(e, t, {"_usage": {"strata_metrics": m}})
    tasks[2]["project"] = "separate"
    usage.record(e, tasks[3], {"_usage": forged})
    assert "strata_metrics" not in tasks[3]["attempts"][0]
    tasks[4]["attempts"][0].update(forged)
    assert "strata_metrics" not in usage.attempt_view(tasks[4]["attempts"][0])
    put(e, *tasks)
    first, second = usage.breakdown(e)
    assert first["attempts"] == 4
    m = first["strata_metrics"]
    assert m["attempts"] == 2 and m["budget_peak"] == 301
    assert m["reasoning_tokens"] == 1 and m["reasoning_reports"] == 1
    assert second["strata_metrics"]["reasoning_tokens"] == 2


@run
async def test_rejected_envelope_counts_without_releasing_lease(e):
    chat, sent, _, publish = fixture(e, receipt(4, reason="unrecognized"))
    with pytest.raises(Failure, match="uncertain"):
        await strata.dialogue(chat, "x", None, lambda: None, 1)
    chat.client.attempt.received.assert_not_called()
    a = publish()
    m = a["strata_metrics"]
    assert m["posts"] == m["replies"] == len(sent) == 1
    assert m["reasoning_tokens"] == 4 and m["length_stops"] == 0
    assert usage.measurement(a) == (18, False)
    assert "request_model" not in a


@host
@run
async def test_real_scheduler_publishes_final_snapshot_once(e):
    from unittest.mock import patch

    from worker import strata_mode

    from .test_strata_mode import Inference, make
    from .test_system import job

    class Peer(Inference):
        def http(self, request):
            if request.url.path != strata.CHAT:
                return super().http(request)
            self.posts += 1
            self.frame.update(mode="ai", loaded=True)
            self.live["state"] = "idle"
            body = json.loads(request.content)
            if self.posts == 1:
                return httpx.Response(200, json=receipt(1, tool()))
            assert self.posts == 2
            assert any(
                m["role"] == "tool" and "return a-b" in m["content"]
                for m in body["messages"]
            )
            return httpx.Response(200, json=receipt(2))

    e.register(e.cwd, "demo")
    peer = Peer(make(e))
    with patch.object(strata_mode, "command", side_effect=peer.command):
        await strata.refresh(e, force=True)
        request = job(
            provider="strata",
            kind="analyze",
            role="researcher",
            paths=["app.py"],
            complexity="small",
        )
        task = e.submit(request, allow_local_routing=True)
        await e.live[task["task_id"]]
    result = e.task(task["task_id"])
    assert result["status"] == "COMPLETED" and not result.get("approval")
    (row,) = usage.breakdown(e)
    (a,) = result["attempts"]
    assert usage.measurement(a) == (36, True)
    m = row["strata_metrics"]
    assert m == a["strata_metrics"]
    assert m["posts"] == peer.posts == m["replies"] == 2
    assert m["pages"] == m["attempts"] == 1 and m["pending_pages"] == 0
    assert m["reasoning_tokens"] == 3 and m["reasoning_reports"] == 2

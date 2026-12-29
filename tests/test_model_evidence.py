"""Offline checks for model provenance, ledger recovery and metering."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from worker import (
    adapters,
    center,
    delivery,
    lab_metrics,
    provider_api,
    providers,
    runtime,
    strata,
    usage,
)
from worker import codex_request as cr
from worker.engine import Engine

from .snapshot_contention import PowerLoss
from .test_codex_request import END, MODEL, POST, PRE, START, TOTAL, TURN, stream
from .test_displacement import cohort, compare
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run, submit
from .test_worker_usage import codex_events


def observation(**changes):
    return {
        "provider": "codex",
        "assigned_model": MODEL,
        "model": MODEL,
        "request_model": MODEL,
        "request_count": 1,
        "transport_usage": TOTAL,
        "failed": False,
    } | changes


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "MATCH"),
        ({"assigned_model": "gpt-0-other"}, "MISMATCH"),
        ({"assigned_model": "UNKNOWN"}, "OBSERVED_ONLY"),
        ({"request_count": True}, "ASSIGNED_ONLY"),
        ({"usage_incomplete": True}, "ASSIGNED_ONLY"),
        ({"assigned_model": "UNKNOWN", "request_model": None}, "UNKNOWN"),
        (
            {"assigned_model": "secret:private", "request_model": "../../private"},
            "UNKNOWN",
        ),
        (
            {
                "assigned_model": "private.gguf",
                "request_model": "gpt-1-sk-abcdefghijklm",
            },
            "UNKNOWN",
        ),
        ({"provider": "kimi"}, "ASSIGNED_ONLY"),
        ({"failed": True}, "MATCH"),
    ],
)
def test_evidence_is_separate_from_success_and_billing(changes, expected):
    a = observation(**changes)
    row = usage.attempt_view(a)
    assert row["attribution"]["comparison"] == expected
    assert row["tokens"] == 45
    assert "private" not in json.dumps(row)
    assert usage.requested_model(a) is None


def test_mixed_models_only_for_independently_reconciled_pairs(e, tmp_path):
    async def check():
        with cr.Observer(tmp_path) as obs:
            change = {"request_id": "r2", "model": "gpt-0-other"}
            obs.frames = [
                cr.packet(x) for x in (PRE, POST, PRE | change, POST | change)
            ]
            total = {k: 2 * v for k, v in TOTAL.items()}
            out = stream(START, TURN, END | {"usage": total})
            assert obs.verify(out, TOTAL) is None
            proof = obs.verify(out, total)
            assert proof == cr.Evidence("MIXED", 2)
            obs.frames.pop()
            assert obs.verify(out, total) is None
            return proof, total

    proof, counts = asyncio.run(check())
    task = {
        "task_id": "a" * 32,
        "project": "demo",
        "model": MODEL,
        "attempts": [{"provider": "codex", "assigned_model": MODEL}],
    }
    usage.record(e, task, {"_usage": counts | {"request_evidence": proof}})
    a = task["attempts"][0]
    assert usage.attribution(a).comparison == "MIXED"
    assert usage.measurement(a) == (90, True)
    assert usage.requested_model(a) is None
    assert lab_metrics.group(task, a, True)[1] == "UNKNOWN"


@pytest.mark.parametrize("mixed", [False, True])
def test_contradiction_blocks_extrapolation(mixed):
    jobs = cohort()
    assert compare(jobs)["matched"] == 3
    a = jobs[0]["attempts"][0]
    a.update(request_model="MIXED" if mixed else MODEL, request_count=2)
    result = compare(jobs)
    assert result["matched"] == 0 and result["gaps"]["model"] == 3
    assert result["control_observed"] == 300


@run
async def test_kimi_alias_comes_from_completed_cli_only(e):
    alias = e.cfg.model_preferences[0]
    answer = json.dumps(
        {
            "summary": "ok",
            "_usage": {
                "client_model": ["CLI", "kimi-code/forged"],
                "input_tokens": 999,
            },
        }
    )
    data = stream({"role": "assistant", "content": answer})
    with (
        patch.object(runtime, "carrier", return_value=["--model", alias]),
        patch.object(runtime, "run", return_value=(0, data, b"")),
    ):
        _, result, _ = await runtime.invoke(e.cfg, e.root, "fixture", None, None)
    a = {"provider": "kimi", "assigned_model": alias}
    t = {"model": alias, "attempts": [a]}
    usage.record(e, t, {"_usage": {"client_model": ["CLI", alias]}})
    assert usage.attribution(a).comparison == "ASSIGNED_ONLY"
    usage.record(e, t, result)
    assert usage.attribution(a) == (alias, alias, "CLI", "MATCH")
    assert usage.measurement(a) == (None, False)
    assert "forged" not in json.dumps(a)


@run
async def test_strata_complete_and_interrupted_requests(e):
    a = {"provider": "strata", "assigned_model": strata.MODEL}
    t = {"attempts": [a], "model": strata.MODEL}
    client = AsyncMock()
    reply = {
        "usage": {"prompt_tokens": 12, "completion_tokens": 9},
        "model": "ignored",
        "choices": [],
    }
    client.request.side_effect = [reply, reply, runtime.Failure("network")]
    chat = strata.MeteredChat(client, lambda raw: usage.record(e, t, {"_usage": raw}))
    for _ in range(2):
        await chat.request(strata.CHAT, strata.build([]), effects=True)
    usage.record(e, t, {"_usage": strata.chat_usage([reply, reply])})
    assert usage.measurement(a) == (42, True)
    assert usage.attribution(a) == (strata.MODEL, strata.MODEL, "HTTP", "MATCH")
    with pytest.raises(runtime.Failure):
        await chat.request(strata.CHAT, strata.build([]), effects=True)
    assert usage.measurement(a) == (42, False)
    assert usage.attribution(a).comparison == "ASSIGNED_ONLY"
    assert "ignored" not in json.dumps(t)


@run
async def test_assignment_survives_refusal_and_local_handoff(e):
    e.register(e.cwd, "demo")
    a, b = Fake("kimi", "quota"), Fake("codex")
    configure(e, a, b)
    with patch.object(a, "models", return_value=["kimi-code/fixture"]):
        t = await submit(e, provider="kimi", kind="research")
    assert len(a.calls) == len(b.calls) == 1
    assert t["owner"] == "codex"
    for visible in (center.view(t), provider_api.snapshot(e)["jobs"][0]):
        first, second = visible["attempts"]
        assert first["attribution"]["assigned"] == "kimi-code/fixture"
        assert first["attribution"]["comparison"] == "ASSIGNED_ONLY"
        assert first["tokens"] is second["tokens"] is None
        assert second["attribution"]["comparison"] == "UNKNOWN"
    rows = usage.breakdown(e)
    assert {row["model"] for row in rows} == {"UNKNOWN", "kimi-code/fixture"}
    assert sum(row["attempts"] for row in rows) == 2
    for row in lab_metrics.cohorts(e, "demo"):
        assert (
            sum(pair["attempts"] for pair in row["model_pairs"]) == row["attempts"] == 1
        )
    assert "client_model" not in json.dumps(providers.checkpoint(t))


@run
async def test_reply_receipt_crash_preserves_observed_spend_without_retry(e):
    e.register(e.cwd, "demo")

    async def reply(*args):
        return (
            "s",
            {
                "summary": "result",
                "_usage": TOTAL | {"request_evidence": cr.Evidence(MODEL, 1)},
            },
            1,
        )

    agent = Fake("codex", reply)
    configure(e, agent)
    with patch.object(e, "start"):
        key = e.submit(job(kind="research", provider="codex"))["task_id"]
    save = e.save

    def lose(t):
        if t["status"] == "COMPLETED":
            raise PowerLoss()
        return save(t)

    with patch.object(e, "save", lose), pytest.raises(PowerLoss):
        await e.schedule(key)
    stored = e.get(key)
    assert (
        stored["status"] == "RUNNING"
        and delivery.mark(stored["attempts"][0]) == "MAY_HAVE_SENT"
    )
    again = Engine(e.cfg, e.cwd)
    try:
        again.providers.adapters = e.providers.adapters
        await again.recover()
        with patch.object(again, "start") as start:
            again.providers.tick()
            start.assert_not_called()
        assert len(agent.calls) == 1
        t = again.get(key)
        assert (
            delivery.ambiguous(t)
            and t["status"] == providers.WAIT
            and not t.get("approval")
        )
        [a] = t["attempts"]
        assert usage.attribution(a) == ("UNKNOWN", MODEL, "HOOK", "OBSERVED_ONLY")
        assert usage.measurement(a) == (45, True)
        assert usage.codex_usage(again)["input_tokens"] == 34
        [row] = usage.breakdown(again)
        assert row["input_tokens"] == 34 and row["output_tokens"] == 11
        assert row["model"] == MODEL
        assert "request_model" not in json.dumps(providers.checkpoint(t))
    finally:
        await again.close()
        again.db.close()


@run
async def test_failed_publication_does_not_leave_orphan_meter(e):
    agent = adapters.Codex("codex", "Codex")
    configure(e, agent)
    data = codex_events(
        {"type": "turn.started"},
        {"type": "turn.failed", "error": {"message": "quota exceeded"}},
    )
    with patch.object(e, "start"):
        key = e.submit(job(provider="codex", kind="research"))["task_id"]
    save = e.save

    def lose(t):
        if t["attempts"][-1].get("transport_usage"):
            raise PowerLoss()
        return save(t)

    with (
        patch.object(agent, "probe", return_value="CONFIGURED"),
        patch.object(adapters, "codex_carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(1, data, b"")),
        patch.object(e, "save", lose),
        pytest.raises(PowerLoss),
    ):
        await e.schedule(key)
    assert usage.codex_usage(e)["input_tokens"] is None
    assert "transport_usage" not in e.get(key)["attempts"][-1]


@run
async def test_usage_after_exhausted_receipt_writer_is_settled_once(e):
    from .test_lease_contention import writer

    with writer(e) as peer:

        async def hold(*args):
            peer.execute("BEGIN IMMEDIATE")
            return (
                None,
                {
                    "summary": "done",
                    "_usage": TOTAL | {"request_evidence": cr.Evidence(MODEL, 1)},
                },
                1,
            )

        a = Fake("codex", hold)
        configure(e, a)
        e.db.execute("PRAGMA busy_timeout=35")
        t = await submit(e, provider="codex", kind="research")
        i = t["task_id"]
        assert i in e.unsent
        peer.rollback()
    e._retire_unsent()
    e._retire_unsent()
    assert len(a.calls) == 1 and not e.unsent
    task = e.get(i)
    assert delivery.ambiguous(task)
    [attempt] = task["attempts"]
    assert usage.measurement(attempt) == (45, True)
    assert usage.codex_usage(e)["input_tokens"] == 34
    assert usage.attribution(attempt).observed == MODEL
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='LAB_ADAPTER_REPLY'"
        ).fetchone()[0]
        == 1
    )


def test_strata_tool_checkpoints_cannot_certify_entire_invocation(e):
    meter = usage.PendingMeter()
    a = {"provider": "strata", "assigned_model": strata.MODEL}
    t = {"attempts": [a], "owner": "strata", "model": strata.MODEL}
    sample = {"usage": {"prompt_tokens": 12, "completion_tokens": 9}}
    for n in (1, 2):
        meter.strata_prefix(
            e,
            t,
            strata.chat_usage([sample] * n)
            | {"client_model": usage.ClientModel("HTTP", strata.MODEL)},
        )
        checkpoint = json.loads(json.dumps(a))
        assert usage.measurement(checkpoint) == (21 * n, False)
        assert usage.attribution(checkpoint).comparison == "ASSIGNED_ONLY"
    meter.publish(e, t)
    assert usage.measurement(a) == (42, True)
    assert usage.attribution(a).comparison == "MATCH"
    assert "request_model" in a


@run
async def test_missing_answer_keeps_clean_codex_hook_telemetry(e):
    e.cfg.codex_request_metrics = True
    agent = adapters.Codex("codex", "Codex")
    configure(e, agent)
    out = stream(START, TURN, END)

    async def cli(*args, **kwargs):
        return 0, out, b""

    def stub(cfg, sock, observer):
        from .test_codex_request import send

        assert observer
        for event in (PRE, POST):
            send(sock.parent, cr.packet(event))
        return []

    with (
        patch.object(agent, "probe", return_value="CONFIGURED"),
        patch.object(adapters, "codex_carrier", stub),
        patch.object(runtime, "run", cli),
    ):
        t = await submit(e, provider="codex", kind="research")
    a = t["attempts"][0]
    assert t["status"] != "COMPLETED" and usage.measurement(a) == (45, True)
    assert usage.attribution(a).observed == MODEL and usage.requested_model(a) is None


@run
async def test_failed_interim_write_rejoins_fenced_terminal_publication(e):
    attempts = []
    e.db.create_function("fixture_reject", 0, lambda: attempts.append(1) or 1)
    e.db.execute("""CREATE TEMP TRIGGER fail_interim BEFORE INSERT ON jobs
        WHEN json_extract(NEW.body,'$.status')='RUNNING' AND
        json_extract(NEW.body,'$.attempts[0].transport_usage') IS NOT NULL AND fixture_reject()
        BEGIN SELECT RAISE(ABORT,'fixture'); END""")

    async def reply(*args):
        return (
            "s",
            {
                "summary": "result",
                "_usage": TOTAL | {"request_evidence": cr.Evidence(MODEL, 1)},
            },
            1,
        )

    agent = Fake("codex", reply)
    configure(e, agent)
    t = await submit(e, provider="codex", kind="research")
    assert len(agent.calls) == 1 and attempts == [1]
    assert t["status"] == "COMPLETED" and not t.get("approval")
    assert usage.measurement(t["attempts"][0]) == (45, True)
    assert usage.codex_usage(e)["input_tokens"] == 34
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='LAB_ADAPTER_REPLY'"
        ).fetchone()[0]
        == 1
    )

"""Private, non-task transport accounting in the existing model breakdown."""

import json
from unittest.mock import patch

from worker import strata, strata_metrics, strata_mode, usage
from worker.strata_profiles import GLIMMER, QWEN

from .test_strata_mode import Inference, make
from .test_strata_usage import receipt
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@run
async def test_real_consultation_path_and_repeated_reads(e):
    e.register(e.cwd, "demo")
    node = make(e)
    peer = Inference(node)
    reply = receipt(3)
    reply["usage"]["prompt_tokens_details"] = {"cached_tokens": 2}
    with (
        patch.object(strata_mode, "command", side_effect=peer.command),
        patch("tests.test_strata_mode.answer", return_value=reply),
    ):
        result = await strata.consult(
            e,
            "demo",
            {"question": "private-question-demo", "evidence": "private-evidence-demo"},
            lambda: True,
        )
    assert result["status"] == "ok" and peer.posts == 1
    assert not e.all()
    (row,) = usage.breakdown(e, control=True)
    assert usage.breakdown(e, control=True) == [row]
    assert row["model"] == QWEN and row["source"] == "ask_qwen"
    assert row["attempts"] == row["measured"] == row["complete"] == row["requests"] == 1
    assert row["model_source"] == "request"
    assert (
        row["input_tokens"] == 10
        and row["output_tokens"] == 8
        and row["cached_input_tokens"] == 2
    )
    assert row["strata_metrics"]["reasoning_tokens"] == 3
    assert "delivery_counts" not in row
    events = json.dumps(e.events())
    for secret in (
        "private-question-demo",
        "private-evidence-demo",
        "private-trace",
        "inspected",
    ):
        assert secret not in events


def log(e, tool, pid="demo", **kw):
    e.emit(
        "TOOL_COMPLETED",
        source="strata",
        agent="strata",
        project=pid,
        payload={"tool": tool, **kw},
    )


def test_project_model_separation_and_legacy_unknown(e):
    log(e, "ask_qwen")
    log(e, "unsupported")
    for model in (QWEN, GLIMMER):
        for tool in ("memory_answer", "strata_evaluation"):
            raw = {
                "requests": 1,
                "measured_requests": 1,
                "complete_requests": 0,
                "input_tokens": 11,
                "partial": True,
                "prompt": "must not persist",
                "strata_metrics": strata_metrics.Metrics(posts=1),
                "client_model": usage.ClientModel("HTTP", model),
            }
            log(e, tool, pid="other", usage=usage.consultation(model, raw))
    rows = usage.breakdown(e, control=True)
    assert len(rows) == 5
    (old,) = [r for r in rows if r["project_id"] == "demo"]
    assert old["model"] == "UNKNOWN" and old["input_tokens"] is None
    assert old["attempts"] == 1 and old["measured"] == old["complete"] == 0
    assert "must not persist" not in json.dumps(e.events())
    assert {r["model"] for r in rows if r["project_id"] == "other"} == {GLIMMER, QWEN}
    for r in rows:
        if r["project_id"] == "other":
            assert r["input_tokens"] == 11 and r["output_tokens"] is None
            assert r["complete"] == 0 and "model_source" not in r


def test_bad_event_does_not_inflate_counts_or_leak(e):
    log(
        e,
        "memory_answer",
        usage={
            "version": 1,
            "requested": "arbitrary-label",
            "assigned": ["arbitrary-label"],
            "counts": {
                "requests": 1,
                "complete_requests": 2,
                "measured_requests": 1,
                "input_tokens": 99,
            },
            "metrics": {"details": "unexpected-text"},
        },
    )
    log(
        e,
        "memory_answer",
        usage={"version": 2, "requested": GLIMMER, "counts": {"input_tokens": 50}},
    )
    (row,) = usage.breakdown(e, control=True)
    assert row["attempts"] == 2 and row["model"] == "UNKNOWN"
    assert row["input_tokens"] is None and "strata_metrics" not in row
    assert "arbitrary-label" not in json.dumps(row)


@run
async def test_lab_costs_are_one_entry_per_call_and_cache_is_free(e):
    from .test_strata_pair import GOOD, Peer, operation, submit

    peer = Peer(e)
    peer.responses = [[], GOOD, GOOD]
    request = operation(e)
    result = await submit(e, peer, request)
    assert not result["cached"] and peer.posts == 3
    assert (await submit(e, peer, request))["cached"]
    (row,) = usage.breakdown(e, control=True)
    assert not usage.breakdown(e)
    assert all("usage" not in x["sanitized_payload"] for x in e.events())
    assert row["source"] == "strata_evaluation"
    assert row["requests"] == row["attempts"] == row["complete"] == peer.posts == 3
    assert row["input_tokens"] == 30 and row["output_tokens"] == 24
    assert row["strata_metrics"]["reasoning_tokens"] == 9
    assert all(
        t not in json.dumps(e.events()) for t in ("decisions.md", "hidden-oracle")
    )


@run
async def test_invalid_reply_keeps_observed_cost(e):
    e.register(e.cwd, "demo")
    node = make(e)
    peer = Inference(node)
    reply = receipt(2)
    reply["choices"][0]["message"]["content"] = ""
    with (
        patch.object(strata_mode, "command", side_effect=peer.command),
        patch("tests.test_strata_mode.answer", return_value=reply),
    ):
        result = await strata.consult(e, "demo", {"question": "example"}, lambda: True)
    assert result["status"] == "unavailable" and peer.posts == 1
    (row,) = usage.breakdown(e, control=True)
    assert row["requests"] == row["measured"] == 1
    assert row["output_tokens"] == 8 and row["input_tokens"] == 10


def test_unposted_consultation_is_not_a_request(e):
    summary = usage.consultation(
        QWEN,
        strata.chat_usage([{}])
        | {
            "strata_metrics": strata_metrics.Metrics(),
            "partial": True,
        },
    )
    log(e, "ask_qwen", usage=summary)
    (row,) = usage.breakdown(e)
    assert row["attempts"] == 1 and row["requests"] == row["measured"] == 0


def test_inconsistent_counts_not_included(e):
    for counts in (
        {
            "input_tokens": 11,
            "output_tokens": 7,
            "measured_requests": 0,
            "complete_requests": 0,
        },
        {"measured_requests": 1, "complete_requests": 1},
    ):
        log(e, "ask_qwen", usage={"version": 1, "counts": counts | {"requests": 1}})
    (row,) = usage.breakdown(e)
    assert row["attempts"] == 2 and row["measured"] == row["complete"] == 0
    assert row["input_tokens"] is None and row["requests"] is None

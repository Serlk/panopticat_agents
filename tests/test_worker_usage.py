import json
from unittest.mock import AsyncMock

from worker import adapters, runtime, strata, usage
from worker.observe import record as observe

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def test_model_text_cannot_supply_usage():
    text = json.dumps({"summary": "done", "_usage": {"input_tokens": 999}})
    _, result = runtime.parse(json.dumps({"role": "assistant", "content": text}))
    assert "_usage" not in result

    _, result, _ = adapters.codex_result(
        "\n".join(
            map(
                json.dumps,
                [
                    {
                        "type": "item.completed",
                        "item": {"type": "agent_message", "text": text},
                    },
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 22,
                            "cached_input_tokens": 9,
                            "output_tokens": 0,
                        },
                    },
                ],
            )
        ).encode()
    )
    assert result["_usage"] == {
        "input_tokens": 22,
        "output_tokens": 0,
        "cached_input_tokens": 9,
    }
    assert not usage.tokens({"input_tokens": True, "output_tokens": -1})
    assert usage.tokens({"input_tokens": 12, "cached_input_tokens": 13}) == {
        "input_tokens": 12
    }


@run
async def test_strata_sums_observed_completion_metadata(e):
    def answer(message, finish, measured=None):
        return {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": measured,
        }

    client = AsyncMock()
    client.request.side_effect = [
        answer(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            },
            "tool_calls",
            {
                "prompt_tokens": 310,
                "completion_tokens": 42,
                "prompt_tokens_details": {"cached_tokens": 11},
            },
        ),
        answer({"role": "assistant", "content": '{"summary":"done"}'}, "stop"),
    ]
    execute = AsyncMock(return_value={"code": 0, "output": "app.py\n"})
    _, result, _ = await strata.dialogue(client, "test", execute, lambda: None, 2)
    assert result["_usage"] == {
        "input_tokens": 310,
        "output_tokens": 42,
        "cached_input_tokens": 11,
        "requests": 2,
        "measured_requests": 1,
        "complete_requests": 1,
    }


def test_worker_and_chat_usage_have_separate_denominators(e):
    e.register(e.cwd, "demo")
    observe(
        e,
        e.cwd,
        {"kind": "Stop", "session": "local", "turn": "a", "input_tokens": 8},
    )
    observe(e, e.cwd, {"kind": "Stop", "session": "local", "turn": "b"})
    task = {
        "task_id": "c" * 32,
        "project": "demo",
        "model": "UNKNOWN",
        "owner": "codex",
        "attempts": [
            {"provider": "kimi", "model": "fixture-kimi"},
            {"provider": "codex"},
        ],
    }
    usage.record(e, task, {"_usage": {"input_tokens": 100, "output_tokens": 0}})
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)", (task["task_id"], "demo", json.dumps(task))
    )
    old = {
        "task_id": "d" * 32,
        "project": "demo",
        "owner": "kimi",
        "model": "fixture-kimi",
        "history": [[1, "RUNNING", ""], [2, "RUNNING", ""]],
    }
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)", (old["task_id"], "demo", json.dumps(old))
    )
    rows = usage.breakdown(e)
    assert [(r["provider"], r["source"], r["project_id"]) for r in rows] == [
        ("codex", "chat", "demo"),
        ("codex", "worker", "demo"),
        ("kimi", "worker", "demo"),
    ]
    assert [
        (r["attempts"], r["measured"], r["input_tokens"], r["output_tokens"])
        for r in rows
    ] == [(2, 1, 8, None), (1, 1, 100, 0), (3, 0, None, None)]
    assert [r["complete"] for r in rows] == [0, 1, 0]
    assert usage.codex_usage(e)["input_tokens"] == 108


def test_existing_codex_worker_event_uses_matching_attempt(e):
    task = {
        "task_id": "e" * 32,
        "project": "demo",
        "model": "fixture-kimi",
        "owner": "kimi",
        "attempts": [
            {"provider": "codex", "at": 1.0, "end": 5.0},
            {"provider": "kimi", "at": 8.0, "end": 12.0},
            {"provider": "codex", "at": 16.0, "end": 17.0, "transport_usage": {}},
        ],
    }
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        (task["task_id"], "demo", json.dumps(task)),
    )
    e.emit("TURN_COMPLETED", task, source="codex", at=5.1, payload={"input_tokens": 19})
    codex, kimi = usage.breakdown(e)
    assert (
        codex["source"],
        codex["attempts"],
        codex["measured"],
        codex["input_tokens"],
    ) == ("worker", 2, 1, 19)
    assert kimi["input_tokens"] is None


def test_stream_does_not_expose_provider_text():
    assert runtime.progress(b'{"type":"error","message":"private"}') == "error"
    assert (
        runtime.progress(
            b'{"type":"item.completed","item":{"type":"reasoning","text":"private"}}'
        )
        is None
    )
    assert (
        runtime.progress(
            b'{"type":"item.started","item":{"type":"mcp_tool_call","arguments":"private"}}'
        )
        == "mcp.started"
    )
    assert runtime.progress(b"not JSON") is None


def test_transport_bytes_not_tokens(e):
    def put(task):
        e.db.execute(
            "INSERT INTO jobs VALUES(?,?,?)",
            (task["task_id"], "demo", json.dumps(task)),
        )

    put(
        {
            "task_id": "6" * 32,
            "project": "demo",
            "owner": "kimi",
            "input_bytes": 234,
            "output_bytes": 42,
            "history": [[1, "RUNNING", ""]],
        }
    )
    put(
        {
            "task_id": "7" * 32,
            "project": "demo",
            "owner": "codex",
            "input_bytes": 432,
            "output_bytes": 566,
            "attempts": [
                {"provider": "kimi"},
                {"provider": "codex", "input_bytes": 128, "output_bytes": 231},
            ],
        }
    )
    codex, kimi = usage.breakdown(e)
    assert (codex["input_bytes"], codex["output_bytes"]) == (128, 231)
    assert (kimi["input_bytes"], kimi["output_bytes"]) == (234, 42)
    assert codex["input_tokens"] is None and kimi["output_tokens"] is None


def test_codex_timeout_event_is_typed_and_bounded():
    assert (
        runtime.progress(b'{"type":"error","message":"Reconnecting 1/5 (timed out)"}')
        == "connection.timeout"
    )
    assert (
        runtime.progress(
            b'{"type":"item.completed","item":{"type":"agent_message","text":"Reconnecting 1/5 (timed out)"}}'
        )
        is None
    )


def test_attempt_window_includes_failover_and_excludes_expired(e, monkeypatch):
    monkeypatch.setattr(usage.time, "time", lambda: 25000)
    task = {
        "task_id": "a" * 32,
        "project": "demo",
        "owner": "codex",
        "attempts": [
            {"provider": "kimi", "at": 6999},
            {"provider": "kimi", "failed": True, "at": 7000},
            {"provider": "codex", "at": 23000},
        ],
    }
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)", (task["task_id"], "demo", json.dumps(task))
    )
    codex, kimi = usage.breakdown(e)
    assert (kimi["recent_attempts"], kimi["last_attempt"]) == (1, 7000)
    assert (codex["recent_attempts"], codex["last_attempt"]) == (1, 23000)


def test_matched_comparison_counts_review_once_and_supports_negative_savings():
    from .test_displacement import cohort, read
    from .test_displacement import review as linked_review

    jobs = cohort()
    other = jobs[-1]
    review = linked_review(other, "review", 335)
    jobs.append(review)
    row = usage.comparison(jobs)[0]
    assert (row["matched"], row["baseline"] - row["actual"], row["review_tokens"]) == (
        3,
        -35,
        335,
    )
    review["attempts"][0]["usage_incomplete"] = True
    assert usage.comparison(jobs)[0]["matched"] == 0
    del review["attempts"][0]["usage_incomplete"]
    saved = jobs[0].pop("operator_rating")
    assert usage.comparison(jobs)[0]["matched"] == 0
    jobs[0]["operator_rating"] = saved
    queued = {
        **review,
        "task_id": "pending",
        "status": "QUEUED",
        "owner": "unassigned",
        "attempts": [],
    }
    assert usage.comparison([*jobs, queued])[0]["matched"] == 0
    assert usage.comparison([*jobs, {**queued, "root": "/other"}])[0]["matched"] == 3
    review["attempts"][0]["transport_usage"].pop("output_tokens")
    row = usage.comparison(jobs)[0]
    assert row["matched"] == row["measured_reviews"] == 0 and row["reviews"] == 1
    jobs.pop()
    jobs[0]["project"] = "control"
    assert sum(r["matched"] for r in usage.comparison(jobs)) == 0
    jobs[0]["project"] = "demo"
    jobs[0]["category"] = "other"
    assert not usage.comparison(jobs)[0]["matched"]
    other["attempts"].append(read(5, "codex", 77)["attempts"][0])
    row = usage.comparison(jobs)[0]
    assert row["fallback_tokens"] == 77 and not row["matched"]


def test_strata_partial_replies_never_combine_into_complete_measurement(e):
    from worker import lab_metrics, strata, usage

    task = {"attempts": [{"provider": "strata"}]}
    for replies, complete in (
        (
            [{"usage": {"prompt_tokens": 12}}, {"usage": {"completion_tokens": 9}}],
            False,
        ),
        (
            [
                {"usage": {"prompt_tokens": 6, "completion_tokens": 5}},
                {"usage": {"prompt_tokens": 6, "completion_tokens": 4}},
            ],
            True,
        ),
    ):
        usage.record(e, task, {"_usage": strata.chat_usage(replies)})
        assert lab_metrics.measurement(task["attempts"][0]) == (21, complete)


@run
async def test_failed_strata_completion_retains_observed_partial_spend(e):
    import pytest

    from worker.lab_metrics import measurement

    task = {"attempts": [{"provider": "strata"}]}
    client = AsyncMock()
    client.request.side_effect = [
        {"usage": {"prompt_tokens": 12, "completion_tokens": 9}, "choices": []},
        runtime.Failure("network"),
    ]
    chat = strata.MeteredChat(
        client, lambda raw: usage.record(e, task, {"_usage": raw})
    )
    with pytest.raises(runtime.Failure):
        await strata.dialogue(chat, "fixture", None, lambda: None, 1)
    assert measurement(task["attempts"][0]) == (21, True)
    with pytest.raises(runtime.Failure):
        await chat.request(strata.CHAT, {}, effects=True)
    assert measurement(task["attempts"][0]) == (21, False)
    assert "choices" not in json.dumps(task)


def codex_events(*extra):
    return (
        b"\n".join(
            json.dumps(obj).encode()
            for obj in (
                {"type": "turn.started"},
                {
                    "type": "item.completed",
                    "item": {
                        "type": "agent_message",
                        "text": '{"summary":"ok","_usage":{"input_tokens":99999}}',
                    },
                },
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 13,
                        "output_tokens": 5,
                        "cached_input_tokens": 4,
                    },
                },
                *extra,
            )
        )
        + b"\n"
    )


def test_distinct_codex_turns_and_ambiguous_replay(e):
    from worker.lab_metrics import measurement

    task = {
        "task_id": "a" * 32,
        "project": "demo",
        "owner": "codex",
        "attempts": [{"provider": "codex"}],
    }
    end = {"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 1}}
    for extra, expected in (
        (({"type": "turn.started"}, end), (18, False)),
        ((end,), (18, False)),
        (
            (
                {"type": "turn.started"},
                {"type": "turn.completed", "usage": {"output_tokens": 2}},
            ),
            (18, False),
        ),
    ):
        task["attempts"].append({"provider": "codex"})
        result = adapters.codex_result(codex_events(*extra))[1]
        usage.record(e, task, result)
        assert measurement(task["attempts"][-1]) == expected
        usage.record(e, task, result)  # delivery retry
    totals = usage.codex_usage(e)
    assert totals["completed"] == totals["turns"] == 5
    assert totals["measured"] == 3
    assert totals["input_tokens"] + totals["output_tokens"] == 54
    assert totals["partial_attempts"] == 3
    task["attempts"].append({"provider": "codex"})
    usage.record(
        e,
        task,
        adapters.codex_result(
            codex_events({"type": "turn.started"}, {"type": "turn.completed"})
        )[1],
    )
    totals = usage.codex_usage(e)
    assert totals["completed"] == 7 and totals["measured"] == 4
    assert measurement(task["attempts"][-1]) == (18, False)


@run
async def test_codex_quota_after_completion_keeps_counters_through_real_failover(e):
    from unittest.mock import patch

    from worker.lab_metrics import measurement

    from .test_providers import Fake, configure
    from .test_system import submit

    agent = adapters.Codex("codex", "Codex")
    other = Fake("kimi")
    configure(e, agent, other)
    data = codex_events(
        {"type": "turn.started"},
        {"type": "turn.failed", "error": {"message": "quota exceeded"}},
    )
    with (
        patch.object(agent, "probe", return_value="CONFIGURED"),
        patch.object(adapters, "codex_carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(1, data, b"")) as runner,
    ):
        t = await submit(e, provider="codex", kind="research")
    assert runner.await_count == 1 and len(other.calls) == 1
    assert t["status"] == "COMPLETED" and t["owner"] == "kimi"
    failed, final = t["attempts"]
    assert failed["failed"] and measurement(failed) == (18, False)
    assert measurement(final) == (None, False)
    assert usage.codex_usage(e)["input_tokens"] == 13
    assert "99999" not in json.dumps(failed)
    assert usage.breakdown(e)[0]["input_tokens"] == 13
    assert usage.breakdown(e)[0]["complete"] == 0


def test_codex_cumulative_transport_and_missing_usage(e):
    default = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "cache_write_input_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    raw = usage.codex_turns(
        json.dumps({"type": "turn.completed", "usage": default}).encode()
    )
    assert not usage.tokens(raw)
    assert raw["worker_completed"] == 1 and raw["worker_measured"] == 0
    e.register(e.cwd, "demo")
    observe(e, e.cwd, dict(default, kind="turn.completed", session="exec", turn="0"))
    assert usage.codex_usage(e)["measured"] == 0
    [chat] = usage.breakdown(e)
    assert chat["complete"] == chat["measured"] == 0 and chat["input_tokens"] is None
    # Explicit counters from a different transport retain ordinary zero semantics.
    assert usage.measurement(
        {"transport_usage": {"input_tokens": 0, "output_tokens": 0}}
    ) == (0, True)
    now = {"input_tokens": 30, "output_tokens": 11, "cached_input_tokens": 5}
    raw = usage.codex_turns(
        codex_events({"type": "turn.started"}, {"type": "turn.completed", "usage": now})
    )
    assert usage.tokens(raw) == now
    assert raw["worker_measured"] == 2


def test_managed_exec_deltas_ignore_repeats_and_restarts():
    import observe as hook

    previous = {}
    first = {"input_tokens": 13, "output_tokens": 5, "cached_input_tokens": 4}
    second = {"input_tokens": 30, "output_tokens": 11, "cached_input_tokens": 5}
    assert hook.exec_delta(None, previous) == {}
    assert hook.exec_delta({k: 0 for k in first}, previous) == {}
    assert hook.exec_delta(first | {"summary": "private"}, previous) == first
    assert hook.exec_delta(first, previous) == {}
    assert hook.exec_delta(second, previous) == {
        "input_tokens": 17,
        "output_tokens": 6,
        "cached_input_tokens": 1,
    }
    assert hook.exec_delta(first, previous) == {}
    assert previous == second
    assert hook.exec_delta({"input_tokens": True, "output_tokens": -1}, previous) == {}


def test_managed_exec_jsonl_to_observer(e):
    import runpy
    from unittest.mock import patch

    import pytest

    import observe as hook

    e.register(e.cwd, "demo")
    events = [
        {"type": "thread.started", "thread_id": "fixture"},
        {"type": "turn.started"},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
        {"type": "turn.started"},
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 30,
                "output_tokens": 11,
                "summary": "do-not-retain",
            },
        },
        {"type": "turn.started"},
        {"type": "turn.completed", "usage": {"input_tokens": 0, "output_tokens": 0}},
    ]
    events.extend(
        [
            {"type": "turn.started"},
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 45, "output_tokens": 16},
            },
        ]
    )
    with (
        patch.object(hook.sys, "argv", ["observe.py", "exec"]),
        patch.object(hook.subprocess, "Popen") as start,
        patch.object(hook.socket, "socket") as sock,
        pytest.raises(SystemExit) as stopped,
    ):
        child = start.return_value.__enter__.return_value
        child.stdout = [json.dumps(event).encode() + b"\n" for event in events]
        child.wait.return_value = 0
        runpy.run_path(hook.__file__, run_name="__main__")
    assert stopped.value.code == 0 and start.call_count == 1
    sent = sock.return_value.__enter__.return_value.sendall.call_args_list
    assert len(sent) == len(events)
    for call in sent:
        payload = call.args[0]
        assert b"do-not-retain" not in payload
        observe(e, e.cwd, json.loads(payload)["args"])
    summary = usage.codex_usage(e)
    assert (summary["completed"], summary["measured"]) == (4, 3)
    assert (summary["input_tokens"], summary["output_tokens"]) == (45, 16)
    [chat] = usage.breakdown(e)
    assert chat["complete"] == 2 and chat["measured"] == 3


def test_historical_codex_placeholder_is_unreported_without_rewriting_history(e):
    from .test_lab_metrics import put, task, workflows

    zero = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    row = task(e, 2)
    a = row["attempts"][0]
    a["transport_usage"] = zero
    put(e, row)
    e.emit("TURN_COMPLETED", source="codex", project="demo", payload=zero)
    e.emit("TURN_COMPLETED", row, source="codex", payload=zero, key="worker-usage")
    before = e.db.total_changes
    assert usage.measurement(a) == (None, False)
    summary = usage.codex_usage(e)
    assert summary["completed"] == 2 and summary["measured"] == 0
    assert (
        summary["input_tokens"]
        is summary["cached_input_tokens"]
        is summary["output_tokens"]
        is None
    )
    chat, worker = usage.breakdown(e)
    assert chat["measured"] == worker["complete"] == worker["measured"] == 0
    assert worker["input_bytes"] == 100 and worker["input_tokens"] is None
    [model], [group] = workflows(e)
    assert group["covered"] == model["fully_measured_attempts"] == 0
    assert e.db.total_changes == before

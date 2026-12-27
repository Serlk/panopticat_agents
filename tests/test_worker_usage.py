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
    from worker import supervision

    def task(i, provider, cost=None):
        a = {"provider": provider, "failed": False, "end": 2}
        if cost is not None:
            a["transport_usage"] = {
                "input_tokens": cost - 10,
                "cached_input_tokens": 20,
                "output_tokens": 10,
            }
        return {
            "project": "demo",
            "task_id": str(i),
            "owner": provider,
            "kind": "analyze",
            "phase": "analyze",
            "status": "COMPLETED",
            "attempts": [a],
            "summary": "ok",
            "paths": ["a.py"],
        }

    jobs = [task(i, "codex", v) for i, v in enumerate([80, 100, 500])]
    other = task("other", "kimi")
    other["operator_rating"] = {"stamp": supervision.stamp(other), "value": 1}
    review = task("review", "codex", 135)
    review["advisory"] = {"source": "other"}
    jobs.extend([other, review])
    row = usage.comparison(jobs)[0]
    assert (row["matched"], row["baseline"] - row["actual"], row["review_tokens"]) == (
        1,
        -35,
        135,
    )
    review["attempts"][0]["transport_usage"].pop("output_tokens")
    row = usage.comparison(jobs)[0]
    assert row["matched"] == row["measured_reviews"] == 0 and row["reviews"] == 1
    jobs.pop()
    jobs[0]["project"] = "control"
    assert sum(r["matched"] for r in usage.comparison(jobs)) == 0
    jobs[0]["project"] = "demo"
    jobs[0]["category"] = "other"
    assert not usage.comparison(jobs)[0]["matched"]
    other["attempts"].append(task(5, "codex", 77)["attempts"][0])
    row = usage.comparison(jobs)[0]
    assert row["fallback_tokens"] == 77 and not row["matched"]

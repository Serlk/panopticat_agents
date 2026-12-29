"""Operational measurements only, using isolated jobs and controlled adapters."""

import json
from unittest.mock import patch

import pytest

from worker import attempt_environment as env
from worker import lab_metrics, provider_api, providers, runtime

from .test_lab_metrics import put, rag_costs, rag_sample, sample_environment
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


def test_signature_uses_resolved_permissions_not_rag_or_task_text(e):
    adapter = Fake("codex")
    cfg = e.cfg.model_copy(deep=True)
    cfg._tools = ["ls", "cat"]
    t = {
        "owner": "codex",
        "phase": "task",
        "task": "private task",
        "profile": {"codex_selected": {"private-skill": "e" * 64}},
    }

    def capture():
        return env.capture(t, cfg, adapter)

    first = capture()
    assert (
        env.key({"environment_schema": 1, "execution_env": first})
        and not first["pinned"]
    )
    assert first["commands"] > 0
    assert "private" not in repr(first) and str(e.cwd) not in repr(first)
    cfg._tools.reverse()
    cfg.agent_rag = not cfg.agent_rag
    cfg.allowed_projects["demo"].path = "/unrelated"
    t["task"] = "another question"
    assert capture() == first
    original = runtime.command
    with patch.object(
        runtime,
        "command",
        side_effect=lambda name: None if name == "cat" else original(name),
    ):
        no_cat = capture()
        assert no_cat != first and no_cat["commands"] == first["commands"] - 1
    with patch.object(adapter, "model_revision", "a" * 64):
        v1 = capture()
        assert v1 != first and v1["pinned"] and "a" * 64 not in repr(v1)
    with patch.object(adapter, "model_revision", "b" * 64):
        assert capture() != v1
    with patch.object(adapter, "model_revision", "not-a-revision"):
        assert capture() is None
    cfg.resource_limits.memory_mb -= 1
    assert capture() != first
    cfg.resource_limits.memory_mb += 1
    cfg.task_timeout += 1
    assert capture() != first
    cfg.task_timeout -= 1
    cfg._static_read = True
    with patch.object(runtime, "command", side_effect=AssertionError):
        static = capture()
        assert static["access"] == "STATIC" and not static["commands"]
    cfg._static_read = False
    cfg._discard_workspace_changes = True
    assert capture()["access"] == "SNAPSHOT"
    cfg._proposal = True
    assert capture()["access"] == "PROPOSAL"
    cfg._titles_only = True
    assert capture()["access"] == "NONE"


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        {"schema": True},
        {"signature": "short"},
        {"access": "private"},
        {"commands": -1},
        {"pinned": 1},
    ],
)
def test_missing_environment_on_failure_cannot_create_savings(e, invalid):
    jobs = rag_sample(e)
    a = jobs[-1]["attempts"][0]
    if invalid is None:
        del a["execution_env"]
    elif not invalid:
        a["execution_env"] = None
    else:
        a["execution_env"].update(invalid)
    put(e, *jobs)
    result = rag_costs(e)
    assert not result["pairs"] and result["gaps"]["environment"] > 0
    assert sum(c["known_tokens"] for c in lab_metrics.cohorts(e, "demo")) == 660


def test_separate_environments_identical_model_and_profile(e):
    jobs = rag_sample(e)
    for job in jobs[3:]:
        job["attempts"][0]["execution_env"]["signature"] = "d" * 64
    put(e, *jobs)
    result = rag_costs(e)
    assert result["pairs"] == [] and result["insufficient"] == 2
    rows = lab_metrics.cohorts(e, "demo")
    assert len(rows) == 2 and len({r["environment"]["group"] for r in rows}) == 2
    assert sorted(r["known_tokens"] for r in rows) == [300, 360]
    assert all(c * 64 not in json.dumps([rows, result]) for c in ("e", "d"))
    for job in jobs[3:]:
        job["attempts"][0]["execution_env"] = sample_environment()
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(job), job["task_id"])
        )
    [pair] = rag_costs(e)["pairs"]
    assert pair["environment"] == lab_metrics.cohorts(e, "demo")[0]["environment"]
    assert pair["components"][0]["enabled"] == 360
    assert "e" * 64 not in json.dumps(pair)


@run
async def test_real_dispatch_captures_before_transport_and_protects_boundary(e):
    agent = Fake("codex")
    configure(e, agent)
    e.cfg.agent_rag = False

    async def verify_dispatch(cfg, folder, prompt, sid, execute):
        t = next(t for t in e.all() if t["status"] == "RUNNING")
        attempt = t["attempts"][0]
        assert attempt["execution_env"] == env.capture(t, cfg, agent)
        assert attempt["execution_env"]["signature"] not in prompt
        return None, {"summary": "done", "execution_env": sample_environment()}, 1

    agent.action = verify_dispatch
    t = await submit(e, provider="codex", kind="analyze", paths=["app.py"])
    assert t["status"] == "COMPLETED"
    stamp = t["attempts"][0]["execution_env"]
    assert stamp["access"] == "SNAPSHOT" and stamp != sample_environment()
    assert stamp["signature"] not in json.dumps(providers.checkpoint(t))
    assert stamp["signature"] not in json.dumps(provider_api.snapshot(e))
    assert stamp["signature"] not in json.dumps(e.events())
    agent.action = "quota"
    failed = await submit(e, provider="codex", kind="analyze", paths=["app.py"])
    assert failed["attempts"][0]["execution_env"] == stamp


@run
async def test_measurement_failure_does_not_change_permissions_or_dispatch(e):
    agent = Fake("kimi")
    configure(e, agent)
    with patch.object(env, "capture", side_effect=OSError):
        task = await submit(e, provider="kimi", kind="analyze")
    assert task["status"] == "COMPLETED" and not task["attempts"][0]["execution_env"]
    assert len(agent.calls) == 1


def test_legacy_preserves_spend_and_does_not_block_new_epoch(e):
    rows = rag_sample(e)
    from copy import deepcopy

    legacy = deepcopy(rows[-1])
    legacy["task_id"] = "0" * 32
    attempt = legacy["attempts"][0]
    del attempt["environment_schema"], attempt["execution_env"]
    put(e, *rows, legacy)
    report = rag_costs(e)
    assert report["gaps"]["environment"] == 1 and report["incomplete"] == 1
    [pair] = report["pairs"]
    assert pair["components"][0]["enabled"] == 360
    assert sum(r["known_tokens"] for r in lab_metrics.cohorts(e, "demo")) == 840


def test_same_author_environment_switch_has_cost_but_no_single_quality_credit(e):
    rows = rag_sample(e)
    t = rows[3]
    first = t["attempts"][0]
    first["failed"] = True
    t["attempts"].append(
        first
        | {
            "at": 19,
            "end": 20,
            "failed": False,
            "execution_env": sample_environment() | {"signature": "f" * 64},
        }
    )
    put(e, *rows)
    metrics = lab_metrics.cohorts(e, "demo")
    assert len(metrics) == 2 and sum(m["accepted"] for m in metrics) == 5
    assert sum(m["outcome_samples"] for m in metrics) == 5
    assert sum(m["known_tokens"] for m in metrics) == 720
    [pair] = rag_costs(e)["pairs"]
    assert pair["enabled"]["accepted"] == 3
    assert pair["components"][0]["enabled"] == 420


def test_only_mounted_trusted_assets_change_signature(e):
    from worker import adapters

    cfg = e.cfg.model_copy(deep=True)
    cfg._static_read = True
    agent = adapters.Kimi("kimi", "fixture")
    t = {"owner": "kimi", "phase": "analyze"}
    with patch.object(env, "asset_digest", wraps=env.asset_digest) as assets:
        initial = env.capture(t, cfg, agent)
    assert {call.args[0] for call in assets.call_args_list} == {
        "reader.json",
        "reader.md",
        "bridge.py",
    }
    original = env.asset_digest
    with patch.object(
        env,
        "asset_digest",
        side_effect=lambda name: "e" * 64 if name == "reader.md" else original(name),
    ):
        assert initial != env.capture(t, cfg, agent)


@run
async def test_six_dispatches_keep_rag_as_the_only_changed_condition(e):
    from worker import supervision

    class Measured(Fake):
        def models(self, cfg):
            return ["fixture-model"]

    async def transport(cfg, folder, prompt, sid, execute):
        return (
            None,
            {
                "summary": "result",
                "_usage": {
                    "input_tokens": 70 if cfg.agent_rag else 90,
                    "output_tokens": 10,
                },
            },
            5,
        )

    agent = Measured("codex", transport)
    configure(e, agent)
    e.cfg.local_order = False
    e.cfg.task_timeout = 120
    for enabled in (False, True) * 3:
        e.cfg.agent_rag = enabled
        t = await submit(e, provider="codex", kind="analyze", paths=["app.py"])
        assert t["status"] == "COMPLETED"
        assert t["attempts"][0]["rag_assigned"] is enabled
        # Synthetic independent disposition for the disposable task.
        supervision.rate(e, t["task_id"], supervision.stamp(t), 1)
    report = rag_costs(e)
    assert report["eligible"] == 6 and report["incomplete"] == 0
    [group] = report["pairs"]
    assert group["environment"]["timeout_seconds"] == 120
    assert group["components"] == [
        {"provider": "codex", "model": "fixture-model", "enabled": 240, "disabled": 300}
    ]

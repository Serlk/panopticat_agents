"""Accounting from synthetic HTTP over disposable project snapshots only."""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from worker import lab_api, strata, strata_lease
from worker import lab_registry as reg
from worker import strata_costs as costs
from worker.store import Store

from .test_strata_pair import GOOD, Peer, operation, submit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def report(e):
    return costs.project(e, reg.scope(e, "demo"))


async def interrupted(e, *, prepare=True):
    peer = Peer(e, prepare=prepare)
    if prepare:
        op = operation(e)
    else:
        op = operation(
            e,
            query="add",
            paths=["app.py"],
            expected={
                "answers": ["a-b"],
                "required": [{"path": "app.py", "line": 1}],
                "no_answer": False,
            },
        )
    with pytest.raises(ValueError):
        await submit(e, peer, op, lambda: not peer.posts)
    assert peer.posts == 1
    return peer


@host
@run
async def test_interrupted_usage_survives_restart_without_replay(e):
    peer = await interrupted(e)
    saved = report(e)
    assert saved["interrupted"] == 1 and saved["recorded"] == 0
    assert saved["modes"]["high"]["attempts"] == 0
    row = saved["modes"]["none"]
    assert row["attempts"] == row["replies"] == row["posts"] == row["complete"] == 1
    assert row["ms"] > 0
    assert row["input_tokens"] == {"observed": 10, "reports": 1}
    assert row["output_tokens"] == {"observed": 8, "reports": 1}
    assert row["reasoning_tokens"] == {"observed": 3, "reports": 1}
    assert row["cached_input_tokens"] == {"observed": None, "reports": 0}
    assert lab_api.view(e, "demo")["strata_costs"] == saved
    encoded = json.dumps(saved)
    for term in ("SQLite", "decisions.md", "hidden-oracle", operation(e).revision):
        assert term not in encoded
    store = Store(e.cfg, read_only=True)
    try:
        assert costs.project(store, reg.scope(e, "demo")) == saved
        assert costs.project(store, "0" * 64)["interrupted"] == 0
    finally:
        store.db.close()
    with pytest.raises(ValueError):
        await submit(e, peer, operation(e))
    assert peer.posts == 1 and report(e) == saved


@host
@run
async def test_only_one_measurement_per_generation(e):
    peer = Peer(e)
    peer.responses = [[], GOOD, GOOD]
    op = operation(e)
    await submit(e, peer, op)
    result = report(e)
    assert result["recorded"] == 1
    normal, high = (result["modes"][mode] for mode in costs.MODES)
    assert (
        normal["posts"] == 2
        and normal["corrections"] == 1
        and normal["input_tokens"]["observed"] == 20
    )
    assert high["posts"] == 1 and high["output_tokens"]["observed"] == 8
    assert (await submit(e, peer, op))["cached"]
    assert report(e) == result and peer.posts == 3


@host
@run
async def test_unknown_completion_usage_is_observed_but_lease_held(e):
    peer = Peer(e)

    def unknown(request):
        response = peer.http(request)
        if request.url.path != strata.CHAT:
            return response
        envelope = response.json()
        envelope["choices"][0]["finish_reason"] = "unknown"
        return httpx.Response(200, json=envelope)

    peer.node.adapter.client.transport = httpx.MockTransport(unknown)
    with pytest.raises(ValueError):
        await submit(e, peer, operation(e))
    assert strata_lease.current(e)["phase"] == "VERIFYING"
    row = report(e)["modes"]["none"]
    assert (
        row["posts"] == 1
        and row["replies"] == 0
        and row["input_tokens"]["observed"] == 10
    )
    assert row["complete"] == 1 and row["pending"] == 0
    assert strata_lease.current(e)["phase"] == "VERIFYING"


@host
@run
async def test_unmeasured_post_is_not_zero(e):
    peer = Peer(e)
    peer.code = 503
    with pytest.raises(ValueError):
        await submit(e, peer, operation(e))
    row = report(e)["modes"]["none"]
    assert row["posts"] == 1 and row["complete"] == 0
    assert row["input_tokens"]["observed"] is None and row["replies"] == 0
    assert peer.posts == 1


@host
@run
async def test_disconnect_after_first_arm_keeps_both_charges(e):
    peer = Peer(e)
    with pytest.raises(ValueError):
        await submit(e, peer, operation(e), lambda: peer.posts < 2)
    result = report(e)
    assert result["interrupted"] == 1 and result["recorded"] == 0
    assert all(r["posts"] == 1 for r in result["modes"].values())


@host
@run
async def test_revoked_authority_still_counts_prior_costs(e):
    peer = Peer(e)
    peer.after = lambda: setattr(
        e.cfg.allowed_projects["demo"], "strata_readonly", False
    )
    with pytest.raises(ValueError):
        await submit(e, peer, operation(e))
    assert report(e)["modes"]["none"]["complete"] == 1
    assert peer.posts == 1


@host
@run
async def test_cancel_during_transport(e):
    peer = Peer(e)

    async def hang(request):
        if request.url.path != strata.CHAT:
            return peer.http(request)
        raise asyncio.CancelledError

    peer.node.adapter.client.transport = httpx.MockTransport(hang)
    with pytest.raises(asyncio.CancelledError):
        await submit(e, peer, operation(e))
    row = report(e)["modes"]["none"]
    assert row["posts"] == 1 and row["input_tokens"]["observed"] is None
    assert strata_lease.current(e)["phase"] == "VERIFYING"


@host
@run
async def test_unfinished_write_reports_unknown_without_retry(e):
    peer = Peer(e)
    seen = []

    async def crash(*args, **kwargs):
        seen.append(report(e))
        raise OSError("fixture disk unavailable")

    original = costs.checkpoint

    async def partial(*args, **kwargs):
        if kwargs.get("elapsed") is not None:
            return await crash()
        return await original(*args, **kwargs)

    with patch.object(costs, "checkpoint", side_effect=partial), pytest.raises(OSError):
        await submit(e, peer, operation(e))
    assert seen[0]["started"] == 1 and seen[0]["modes"]["none"]["pending"] == 1
    row = report(e)["modes"]["none"]
    assert (
        row["unknown_posts"] == 1
        and row["input_tokens"]["observed"] is None
        and row["ms"] is None
    )
    assert peer.posts == 1


@host
@run
async def test_write_guard_before_call(e):
    peer = Peer(e)
    with patch.object(costs, "checkpoint", side_effect=OSError), pytest.raises(OSError):
        await submit(e, peer, operation(e))
    assert not peer.posts
    assert report(e)["interrupted"] == 1


@host
@run
async def test_invalid_or_historical_records_do_not_count(e):
    await interrupted(e)
    query = "UPDATE lab_objects SET body=? WHERE kind='strata_pair'"
    original = json.loads(
        e.db.execute(
            "SELECT body FROM lab_objects WHERE kind='strata_pair'"
        ).fetchone()[0]
    )
    for key, tag in (("HISTORICAL", "historical"), ("INVALID", "invalid")):
        e.db.execute(query, (json.dumps(original | {"status": key}),))
        assert report(e)[tag] == 1 and not report(e)["modes"]["none"]["attempts"]
    old = {k: v for k, v in original.items() if not k.startswith("ledger")}
    e.db.execute(query, (json.dumps(old),))
    assert report(e)["legacy"] == 1
    original["ledger"]["calls"][0]["input_tokens"] = 99
    for bad in [json.dumps(original), "{", "x" * 17000, "[]"]:
        e.db.execute(query, (bad,))
        assert report(e)["invalid"] == 1 and not report(e)["modes"]["none"]["attempts"]


@host
@run
async def test_bounded_project_window(e):
    peer = Peer(e)
    await submit(e, peer, operation(e, position=0))
    await submit(e, peer, operation(e, position=1, query="unknownwords"))
    ns = reg.scope(e, "demo")
    with patch.object(costs, "WINDOW", 1):
        info = costs.project(e, ns)
    assert (
        info["truncated"]
        and info["recorded"] == 1
        and info["modes"]["none"]["posts"] == 0
    )
    plan = " ".join(
        row[-1] for row in e.db.execute("EXPLAIN QUERY PLAN " + costs.QUERY, (ns, 101))
    )
    assert "lab_strata_pair_starts" in plan and "TEMP B-TREE" not in plan


@host
@run
async def test_preflight_has_known_zero_posts(e):
    peer = Peer(e)
    with (
        patch.object(
            e.providers.adapters["strata"],
            "invoke",
            return_value={"status": "unavailable"},
        ),
        pytest.raises(ValueError),
    ):
        await submit(e, peer, operation(e))
    observed = report(e)["modes"]["none"]
    assert (
        observed["attempts"] == 1
        and observed["unknown_posts"] == 0
        and observed["posts"] == 0
    )
    assert observed["ms"] is not None and observed["input_tokens"]["observed"] is None
    assert peer.posts == 0


@host
@run
async def test_bad_text_encoding_does_not_hide_other_pairs(e):
    peer = Peer(e)
    await submit(e, peer, operation(e))
    await submit(e, peer, operation(e, position=1, query="unknownwords"))
    e.db.execute("""UPDATE lab_objects SET body=CAST(X'FF' AS TEXT) WHERE kind='strata_pair'
                AND id=(SELECT id FROM lab_history WHERE kind='strata_pair' ORDER BY seq DESC LIMIT 1)""")
    info = lab_api.view(e, "demo")["strata_costs"]
    assert (
        info["invalid"] == 1
        and info["recorded"] == 1
        and info["modes"]["high"]["posts"] == 1
    )


@host
@run
async def test_real_exit_with_unfinished_second_call(e):
    import subprocess
    import sys

    from .test_memory import setup

    setup(e)
    script = """
import asyncio, os, sys
from pathlib import Path
from worker.engine import Engine
from worker.policy import ROOT,load
from tests.test_strata_pair import Peer,operation,submit

cfg=load(ROOT/'config.example.toml')
cfg.workspace_root=sys.argv[1]
cfg.allowed_projects["demo"].path=sys.argv[2]
cfg.allowed_projects["demo"].exclude=["deny.md"]
cfg.local_order=True
engine=Engine(cfg,Path(sys.argv[2]))
peer=Peer(engine,prepare=False)
def terminate():
    if peer.posts==2:
        os._exit(37)
peer.after=terminate
asyncio.run(submit(engine,peer,operation(engine)))
"""
    child = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-B", "-c", script, str(e.root), str(e.cwd)],
        timeout=12,
        check=False,
    )
    assert child.returncode == 37
    strata_lease.recover(e)
    assert strata_lease.current(e)["phase"] == "VERIFYING"
    info = report(e)
    assert info["started"] == 1 and info["recorded"] == 0 and info["interrupted"] == 0
    assert info["modes"]["none"]["input_tokens"] == {"observed": 10, "reports": 1}
    unknown = info["modes"]["high"]
    assert unknown["attempts"] == unknown["pending"] == unknown["unknown_posts"] == 1
    assert unknown["output_tokens"]["observed"] is None
    peer = Peer(e, prepare=False)
    assert e.providers.read("pool/strata")["reason"] == "uncertain"
    with pytest.raises(ValueError, match="project policy"):
        await submit(e, peer, operation(e))
    assert not peer.posts and report(e) == info
    assert strata_lease.current(e)["phase"] == "VERIFYING"


@host
@run
async def test_restored_pairs_are_history_only(e):
    from worker import lab_backup

    await interrupted(e)
    ns = reg.scope(e, "demo")
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_backup.restrict_restored(e, dst)
        lab_backup.verify(dst)
        info = costs.project(dst, ns)
        assert info["historical"] == 1 and info["modes"]["none"]["attempts"] == 0
        assert (
            dst.db.execute(
                "SELECT COUNT(*) FROM lab_holdouts WHERE scope=?", (ns,)
            ).fetchone()[0]
            >= 2
        )
        assert report(e)["interrupted"] == 1
    finally:
        dst.db.close()

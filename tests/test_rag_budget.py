"""One real packer and one query batch per paired trial on isolated repositories."""

import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from worker import briefing, local_order, memory, rag_budget
from worker import rag_compare as rc

from .test_rag_abstention import encode
from .test_rag_compare import fake, init, replay
from .test_rag_reports import COMPARE, HISTORY, client, inputs, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@host
@run
async def test_same_input_repacked_without_more_queries(e):
    op = await init(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as calls,
        patch.object(briefing, "rank", wraps=briefing.rank) as ranked,
    ):
        standard = await replay(e, op)
        assert "budget" not in standard
        count = ranked.call_count
        for i, size in enumerate([2400, 128], 2):
            op.context_budget = size
            report = await replay(e, op)
            assert calls.await_count == i and ranked.call_count == count * i
            assert report["snapshot"] == standard["snapshot"]
            assert report["case_digest"] == standard["case_digest"]
            arms = report["arms"]
            assert (
                arms["current"]["strategy"] == standard["arms"]["current"]["strategy"]
            )
            trial = report["budget"]
            assert trial["limit"] == size and trial["pack_ms"]["samples"] == 2
            assert arms["budget"]["measurements"]["latency_ms"]["samples"] == 0
            assert arms["budget"]["measurements"]["context_bytes"]["p95"] <= size
            assert not trial["controls"] and trial["outcome"] != "REVIEW_SAMPLE"
            if i == 2:
                assert trial["same"] == 2 and trial["changed"] == 0
                assert trial["bytes_saved"] == 0 and trial["lost_refs"] == 0
                assert arms["budget"]["scores"] == arms["current"]["scores"]
                config = arms["budget"]["strategy"]
            else:
                assert arms["budget"]["strategy"] != config
                assert trial["bytes_saved"] > 0
    for value in (0, 127, 2401, "500", 129.5, True):
        with pytest.raises(ValidationError):
            rc.Sample.model_validate(op.model_dump() | {"context_budget": value})


def step(r, before, after, labels=None):
    q = rc.Question(query="fixture", relevance=labels or {}, no_answer=not labels)
    with patch.object(briefing, "pack", return_value=after):
        r.measure(q, [], before)


def test_swapped_hits_and_negative_controls_cannot_cancel_out():
    r = rag_budget.Replay(500, 3)
    a, b = {"path": "a"}, {"path": "b"}
    step(r, [a], [b], {"a": 1, "b": 1})
    step(r, [b], [a], {"a": 1, "b": 1})
    step(r, [], [b])
    step(r, [b], [])
    s = r.report()
    assert s["lost_paths"] == s["gained_paths"] == 2
    assert s["new_false_hits"] == s["remaining_false_hits"] == 1
    assert s["control_before"] == s["control_after"] and s["outcome"] == "REGRESSION"


def test_relevant_symbol_loss_and_grade_regression_even_with_identical_path_sets():
    r = rag_budget.Replay(500, 3)
    a, b = {"path": "мир", "line": 2}, {"path": "a"}
    step(r, [a, b], [b, a], {"мир": 3, "a": 1})
    step(r, [a], [a | {"line": 1}], {"мир": 3})
    s = r.report()
    assert s["worse_queries"] == s["lost_refs"] == 1
    assert s["lost_paths"] == 0 and s["outcome"] == "REGRESSION"


@pytest.mark.parametrize(("grade", "loss"), [(1.00000000000001, 0), (1.0000001, 1)])
def test_fractional_grade_ties_agree_with_paired_metrics(grade, loss):
    a, b = {"path": "a"}, {"path": "b"}
    labels = {"a": grade, "b": 1}
    r = rag_budget.Replay(500, 3)
    step(r, [a, b], [b, a], labels)
    case = rc.metrics.EvaluationCase(
        id="pair",
        relevance=labels,
        baseline=rc.metrics.Ranking(ids=["a", "b"]),
        candidate=rc.metrics.Ranking(ids=["b", "a"]),
    )
    pair = rc.metrics.compare_rankings([case], None, None, 3)
    assert (
        r.report()["worse_queries"] == pair["paired_delta"]["ndcg_at_k"]["loss"] == loss
    )


def test_only_positive_savings_with_coverage_are_reviewable():
    r = rag_budget.Replay(500, 3)
    hit = {"path": "мир"}
    noise = {"path": "unrelated"}
    step(r, [hit], [hit], {"мир": 1})
    assert r.report()["outcome"] == "INCONCLUSIVE"
    step(r, [noise], [])
    assert r.report()["outcome"] == "NO_POSITIVE_SAVING"
    step(r, [hit, noise], [hit], {"мир": 1})
    s = r.report()
    assert s["outcome"] == "REVIEW_SAMPLE"
    assert s["candidate_bytes"] == 2 * len(briefing.encode([hit]).encode()) + 2
    step(r, [hit], [hit], {"мир": 1, "missing": 1})
    assert r.report()["outcome"] == "INCONCLUSIVE"


@host
@run
async def test_budget_archive_private_and_opt_in(e):
    params = await inputs(e) | {"archive": True}
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode) as calls,
        ):
            for path in ("../app.py", "untracked.md"):
                bad = json.loads(json.dumps(params))
                bad["cases"][0]["relevance"] = {path: 1}
                assert (
                    await c.post(COMPARE, json=bad | {"context_budget": 128})
                ).status_code == 409
            assert not calls.called
            assert (await c.post(COMPARE, json=params)).is_success
            live = (await c.post(COMPARE, json=params | {"context_budget": 128})).json()
            assert calls.await_count == 2
        assert "budget" not in (await c.get(HISTORY + "?version=1")).json()["report"]
        saved = (await c.get(HISTORY)).json()["report"]
        assert saved["budget"] == live["budget"]
        assert saved["budget"]["controls"] == 1
        assert (
            saved["arms"]["budget"]["control_bytes"]["mean"]
            == saved["budget"]["control_after"]
        )
        assert not any(
            token in repr(saved)
            for token in ("zebraunique", "timing.py", "case_digest", "ranking_digest")
        )
        await pair(e, c, "read")
        assert (await c.get(HISTORY)).status_code == 403

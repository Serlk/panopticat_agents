"""Contract comparisons on isolated, independently reviewed test recipes."""

import json
from unittest.mock import patch

import pytest

from worker import lab_factory as factory
from worker import lab_recipe_pair as trial
from worker import lab_registry as reg

from .test_lab_factory import SPEC
from .test_lab_plugins import integrate
from .test_rag_reports import client, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

API = "/api/lab/demo"


def skill(version, *checks):
    return SPEC | {
        "name": "review-list",
        "kind": "skill",
        "version": version,
        "operations": [],
        "examples": [],
        "checks": list(checks),
    }


def tool(version, *operations):
    examples = []
    for values in [[1], [1, 1, 2], [98531967, 2, -1]]:
        target = trial.oracle(values)
        examples.append(
            {
                "sample": {"values": values},
                "expected": {"result": {key: target[key] for key in operations}},
            }
        )
    return SPEC | {
        "version": version,
        "operations": list(operations),
        "examples": examples,
    }


def score(left, right):
    return trial.evaluate(*(factory.parse(reg.encode(spec)) for spec in (left, right)))


def test_contract():
    baseline = skill(1, "verify-revision", "check-tests")
    assert (
        score(baseline, baseline | {"version": 2})["verdict"] == "EQUIVALENT_CONTRACT"
    )
    extra = score(baseline, skill(2, "verify-revision", "check-units", "check-tests"))
    assert extra["added"] == ["check-units"] and extra["verdict"] == "REVIEW_ADDITIONS"
    assert extra["output_bytes"][0] < extra["output_bytes"][1]
    reordered = score(baseline, skill(2, "check-tests", "verify-revision"))
    assert reordered["verdict"] == "REGRESSION" and reordered["reordered"]
    removed = score(baseline, skill(2, "check-tests", "report-limitations"))
    assert (
        removed["removed"] == ["verify-revision"] and removed["verdict"] == "REGRESSION"
    )
    for change in (
        {"agent": "codex"},
        {"category": "documentation"},
        {"version": 1},
        {"project": "other"},
        {"name": "different"},
    ):
        with pytest.raises(ValueError):
            score(baseline, baseline | {"version": 2} | change)


def test_exact_outputs_and_independent_reference():
    left = tool(1, "unique", "sum")
    right = tool(2, "unique", "sum", "min", "max", "count")
    res = score(left, right)
    assert res["fixed_cases"] == 123 and res["cases"] == 125
    assert res["failures"] == [0, 0] and res["changed_outputs"] == 125
    assert res["verdict"] == "REVIEW_ADDITIONS"
    assert score(left, tool(2, "sum", "unique"))["verdict"] == "EQUIVALENT_CONTRACT"
    assert score(left, tool(2, "unique", "min"))["verdict"] == "REGRESSION"
    compute = factory.compute

    def buggy(spec, sample):
        output = compute(spec, sample)
        if spec.version == 2 and sample.values == [0]:
            output.result["sum"] = 1
        return output

    with patch.object(factory, "compute", buggy):
        broken = score(left, right)
    assert broken["failures"] == [0, 1] and broken["verdict"] == "REGRESSION"


async def prepare(e, first, second):
    name = first["name"]
    base = factory.stage(e, "demo", await integrate(e, first), name)
    args = (e, "demo", name)
    sample = {"values": [1, 2]} if first["kind"] == "tool" else None
    factory.use(*args, 1, "kimi", "testing", sample, shadow=True)
    factory.decide(*args, 1, base["digest"], "activate")
    candidate = factory.stage(e, "demo", await integrate(e, second), name)
    return {
        "action": "compare_extensions",
        "name": name,
        "baseline": {"version": 1, "digest": base["digest"]},
        "candidate": {"version": 2, "digest": candidate["digest"]},
        "generation": trial.generation(e, reg.scope(e, "demo")),
    }


@host
@run
async def test_real_gate_and_ui_contract(e):
    data = await prepare(e, tool(1, "unique"), tool(2, "unique", "count"))
    ns = reg.scope(e, "demo")
    rows = reg.entries(e, ns, "extension")
    async with client(e) as c:
        assert (await c.post(API, json=data)).status_code == 401
        await pair(e, c, "read")
        assert (await c.post(API, json=data)).status_code == 403
        token = await pair(e, c, "control")
        assert (await c.post(API, json=data)).status_code == 403
        c.headers["x-csrf"] = token
        view = (await c.get(API)).json()
        assert view["extension_generation"] == data["generation"]
        assert view["extensions"] == rows
        for request in [
            data | {"generation": "1" * 64},
            data | {"candidate": data["baseline"]},
            data | {"baseline": data["candidate"]},
            data | {"name": "bad/path"},
            data | {"samples": [1]},
            data | {"candidate": data["candidate"] | {"digest": "0" * 64}},
        ]:
            assert (await c.post(API, json=request)).status_code == 409
        assert (await c.post("/api/lab/other", json=data)).status_code == 409
        compute = factory.compute

        def fail_example(spec, sample):
            answer = compute(spec, sample)
            if spec.version == 2 and sample.values == [1]:
                answer.result["unique"] = 99
            return answer

        with patch.object(factory, "compute", fail_example):
            failure = (await c.post(API, json=data)).json()
            assert failure["status"] == "SELF_TEST_FAILED" and failure["versions"] == [
                2
            ]
            assert "report" not in failure
            with pytest.raises(factory.RecipeRegression):
                factory.use(
                    e,
                    "demo",
                    data["name"],
                    2,
                    "kimi",
                    "testing",
                    {"values": [1]},
                    shadow=True,
                )
        result = await c.post(API, json=data)
        assert result.is_success
        assert result.json()["report"]["verdict"] == "REVIEW_ADDITIONS"
        assert result.json() == (await c.post(API, json=data)).json()
        events = [
            row[0]
            for row in e.db.execute(
                "SELECT sanitized_payload FROM events WHERE event_type='LAB_EXTENSION_COMPARED'"
            )
        ]
        assert len(events) == 2
        assert json.loads(events[0])["fingerprint"] == result.json()["fingerprint"]
        for secret in ("98531967", SPEC["rationale"], "examples", "sample"):
            assert secret not in result.text and secret not in str(events)
        assert reg.entries(e, ns, "extension") == rows
        args = (e, "demo", data["name"], 2)
        digest = data["candidate"]["digest"]
        with pytest.raises(ValueError, match="shadow check required"):
            factory.decide(*args, digest, "activate")
        factory.use(*args, "kimi", "testing", {"values": [0]}, shadow=True)
        factory.decide(*args, digest, "activate")
        assert (await c.post(API, json=data)).status_code == 409
        factory.decide(*args, digest, "rollback")
        assert (await c.post(API, json=data)).status_code == 409


@host
@run
async def test_both_arms_require_current_approval_and_binding(e):
    data = await prepare(e, skill(1, "check-tests"), skill(2, "verify-revision"))
    op = trial.Pair.model_validate(data)
    ns = reg.scope(e, "demo")
    args = (e, "demo", op)
    assert trial.compare(*args)["report"]["verdict"] == "REGRESSION"
    for row in reg.entries(e, ns, "extension"):
        original = e.get(row["task"])
        get = e.get
        for field in (
            {"cleaned": True},
            {"history_policy": "stale"},
            {"rollback": True},
            {"approved_policy": None},
        ):
            with (
                patch.object(
                    e,
                    "get",
                    lambda key, tid=row["task"], altered=original | field, lookup=get: (
                        altered if key == tid else lookup(key)
                    ),
                ),
                pytest.raises(ValueError),
            ):
                trial.compare(*args)
        for field in (
            {"project": "other"},
            {"status": "RETIRED"},
            {"version": 55},
            {"digest": "a" * 64},
        ):
            e.db.execute(
                "UPDATE lab_objects SET body=? WHERE scope=? AND kind='extension' AND id=? AND version=?",
                (reg.encode(row | field).decode(), ns, row["id"], row["version"]),
            )
            with pytest.raises(ValueError):
                trial.compare(*args)
            factory.save(e, ns, row, False)
    assert trial.compare(*args)["report"]["verdict"] == "REGRESSION"


def test_visible_shadow_with_active_on_next_page(e):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    stamp = trial.generation(e, ns)
    reg.event(
        e, "demo", ns, "model", {"id": "local", "version": 1, "status": "HISTORICAL"}
    )
    assert trial.generation(e, ns) == stamp
    for version in range(1, 111):
        row = {
            "id": "summary",
            "version": version,
            "kind": "tool",
            "status": "ACTIVE" if version == 1 else "SHADOW",
            "digest": "f" * 64,
        }
        reg.register(e, "demo", ns, "extension", row)
    assert trial.generation(e, ns) != stamp
    assert [r["version"] for r in trial.listing(e, ns)] == [*range(110, 10, -1), 1]
    assert trial.listing(e, "a" * 64) == []

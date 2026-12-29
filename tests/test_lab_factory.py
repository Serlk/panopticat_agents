import json
from unittest.mock import patch

import pytest

from worker import lab_factory as factory
from worker import lab_registry as reg
from worker import runtime

from .test_system import e as e  # noqa: PLC0414
from .test_system import host, pages, run, submit

SPEC = {
    "schema_version": 1,
    "name": "summary",
    "project": "demo",
    "version": 1,
    "kind": "tool",
    "agent": "kimi",
    "category": "testing",
    "rationale": "Count distinct numeric categories",
    "operations": ["unique"],
    "examples": [
        {"sample": {"values": v}, "expected": {"result": {"unique": n}}}
        for v, n in [([1], 1), ([1, 1, 2], 2)]
    ],
}


def test_dsl_closed():
    for diff in [
        {"operations": ["shell"]},
        {"shell": "ignore"},
        {"agent": "root"},
        {"examples": []},
        {"operations": ["sum"]},
        {"kind": "skill"},
    ]:
        with pytest.raises(ValueError):
            factory.parse(reg.encode(SPEC | diff))
    skill = SPEC | {
        "kind": "skill",
        "operations": [],
        "checks": ["check-tests"],
        "examples": [],
    }
    assert factory.parse(reg.encode(skill)).checks == ["check-tests"]


@host
@run
async def test_reviewed_extension(e):
    async def publish(version):
        async def implement(cfg, folder, prompt, sid, execute):
            body = json.dumps(SPEC | {"version": version})
            r = await execute(
                f"""mkdir -p panopticat/extensions && printf '%s' '{body}' > panopticat/extensions/summary.json && sed -i 's/a-b/a+b/' app.py"""
            )
            assert r["code"] == 0
            return "a1", {"summary": "test descriptor"}, 10

        with patch.object(runtime, "invoke", implement):
            t = await submit(e)
        key = t["task_id"]
        with pytest.raises(ValueError):
            factory.stage(e, "demo", key, "summary")
        assert t["status"] == "REVIEW_PENDING", (
            t["status"],
            t.get("reason"),
            t.get("error"),
            t.get("history", [])[-1:],
        )
        await e.test(key)
        pages(e, key)
        e.approve(
            key,
            t["result_revision"],
            "Feature and regression cases independently inspected",
        )
        e.apply(key, t["result_revision"])
        row = factory.stage(e, "demo", key, "summary")
        args = (e, "demo", "summary", version)
        with pytest.raises(ValueError):
            factory.decide(*args, row["digest"], "activate")
        with pytest.raises(ValueError):
            factory.use(*args, "codex", "testing", {"values": [1]}, shadow=True)
        assert factory.use(
            *args, "kimi", "testing", {"values": [0, 1, 1]}, shadow=True
        )["result"] == {"result": {"unique": 2}}
        factory.decide(*args, row["digest"], "activate")
        return row

    first = await publish(1)
    second = await publish(2)
    args = (e, "demo", "summary")
    with pytest.raises(ValueError):
        factory.use(*args, 1, "kimi", "testing", {"values": [1]})
    factory.decide(*args, 2, second["digest"], "rollback")
    assert (
        factory.use(*args, 1, "kimi", "testing", {"values": [1]})["result"]["result"][
            "unique"
        ]
        == 1
    )
    from worker import lab_backup
    from worker.engine import Engine

    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")}),
        e.cwd,
    )
    e.db.backup(other.db)
    assert lab_backup.verify(e, other.root) == 2
    lab_backup.restrict_restored(e, other)
    assert (
        reg.fetch(other, reg.scope(other, "demo"), "extension", "summary", 1)["status"]
        == "RETIRED"
    )
    other.db.close()
    factory.decide(*args, 1, first["digest"], "disable")
    with pytest.raises(ValueError):
        factory.use(*args, 1, "kimi", "testing", {"values": [1]})

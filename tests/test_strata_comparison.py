"""No inference. Exercise the real blinded harness against a disposable Git fixture."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import strata_comparison as study
from worker import strata_access
from worker.strata_profiles import QWEN

from .test_file_view import commit
from .test_strata import grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

SOURCE = """def read_{i}(table):
    if not table:
        return None
    data = table.get('data')
    if data:
        return data
    return None
"""


def test_hidden_targets():
    payload, target = next(study.examples("data.py", "a" * 40, SOURCE.format(i=4)))
    assert set(payload) == {"question", "evidence"}
    assert target == {
        "function": "read_4",
        "line": 4,
        "path": "data.py",
        "quote": "data = table.get('data')",
    }
    assert study.grade(json.dumps(target), target) == "exact"
    assert study.grade(json.dumps(target | {"function": "different"}), target) == "fact"
    assert study.grade(json.dumps(target | {"line": 5}), target) == "reference"
    assert study.grade(json.dumps(target | {"line": True}), target) == "format"
    assert study.grade('{"line":1,"line":4}', target) == "format"
    assert not list(
        study.examples(
            "data.py", "a" * 40, SOURCE.format(i=1).replace("data", "secret")
        )
    )
    assert not list(study.examples("data.py", "a" * 40, "def bad("))


@run
async def test_two_attempts_and_no_uncommitted_context(e):
    e.register(e.cwd, "demo")
    grant(e)
    paths = [f"module{i}.py" for i in range(10)]
    for i, path in enumerate(paths):
        (e.cwd / path).write_text("".join(SOURCE.format(i=i * 3 + k) for k in range(3)))
    commit(e.cwd)
    root = e.read_project("demo", shared=True)
    revision = strata_access.revision(root)[0]
    (e.cwd / paths[0]).write_text("NEVER_SEND")
    answers = list(study.cases(root, revision, e.cfg.bound, paths))
    assert len(answers) == 30
    args = SimpleNamespace(
        project="demo",
        revision=revision,
        count=30,
        paths=paths,
        model=None,
        confirm=None,
    )
    calls = []

    async def consult(method, payload):
        assert method == "strata_advice" and set(payload) == {"question", "evidence"}
        assert "NEVER_SEND" not in repr(payload)
        i = len(calls)
        calls.append(payload)
        return {
            "status": "ok",
            "model": QWEN,
            "answer": json.dumps(answers[i // 2][1]) if i % 2 and i > 1 else "bad json",
        }

    with (
        patch.object(study, "Engine", return_value=e),
        patch.object(study.policy, "load", return_value=e.cfg),
        patch.object(study.Path, "cwd", return_value=e.cwd),
        patch.object(study.ipc, "call", side_effect=consult),
        patch("builtins.print") as output,
    ):
        await study.run(args)
        assert not calls
        args.model = "qwen"
        with pytest.raises(ValueError, match="plan or model"):
            await study.run(args)
        args.confirm = json.loads(output.call_args.args[0])["plan"]
        await study.run(args)
        report = json.loads(output.call_args.args[0])
        assert len(calls) == 60 and report["first"] == 0 and report["verified"] == 29
        assert (
            report["corrections"] == 30
            and report["errors_per_response"]["format"] == 31
        )
        assert not any("bad json" in str(item) for item in calls)
        args.revision = "f" * 40
        with pytest.raises(ValueError, match="scope changed"):
            await study.run(args)
        assert len(calls) == 60

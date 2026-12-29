"""Risk hints use saved evidence without advancing integration state."""

import json
import time
from unittest.mock import patch

from worker import lab_risk, runtime, trees

from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, run, submit


def save(e, **fields):
    task = {
        "task_id": "a" * 32,
        "project": "demo",
        "history_binding": lab_risk.identity(e.cwd),
        "root": str(e.cwd),
        "status": "REVIEW_PENDING",
        "phase": "task",
        "result_revision": "e" * 64,
        "base_hash": "d" * 64,
        "base_revision": "c" * 40,
        "repository_id": "r" * 24,
        "branch": "main",
        "changed": ["auth/config.py", "Makefile", "../outside", ".env", "private.py"],
        **fields,
    }
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        (task["task_id"], task["project"], json.dumps(task)),
    )
    return task


def test_project_risk_scopes_observations_and_last_test(e):
    e.register(e.cwd, "demo")
    e.cfg.allowed_projects["demo"].exclude = ["private.py"]
    now = time.time() - 10
    job = save(
        e,
        tests=[
            {"at": now, "exit": 0, "revision": "b" * 64},
            {"at": now + 1, "exit": 1, "revision": "e" * 64},
            {"at": now + 2, "exit": 0, "revision": "b" * 64},
        ],
    )
    save(
        e,
        task_id="b" * 32,
        status="RUNNING",
        changed=["auth/config.py"],
        depends_on=[job["task_id"]],
    )
    save(
        e,
        task_id="c" * 32,
        status="FAILED",
        changed=["auth/config.py"],
        tests=[{"at": now, "exit": 1, "revision": "e" * 64}],
    )
    save(e, task_id="d" * 32, status="RUNNING", branch="other")
    save(e, task_id="e" * 32, root="/different/root")
    save(e, task_id="f" * 32, project="other")
    with patch.object(trees, "git", side_effect=AssertionError("Git executed")):
        [row] = lab_risk.project_risks(e, "demo")
    assert row["task_id"] == job["task_id"]
    assert row["result_digest"] == job["result_revision"]
    assert row["requires_independent_review"] is True
    assert set(row["signals"]) == {
        "BUILD_INPUT_CHANGED",
        "CONCURRENT_CHANGE",
        "DOWNSTREAM_TASK",
        "PRIOR_NEGATIVE_EVIDENCE",
        "REVISION_TESTS_FAILED",
        "SENSITIVE_SUBSYSTEM",
    }
    assert row["checks"]["revision_tests"] == "FAILED"
    assert row["checks"]["dependents"] == "OBSERVED"
    assert row["checks"]["source_dependencies"] == "UNKNOWN"
    assert row["checks"]["changed_symbols"] == "UNKNOWN"
    output = json.dumps(row)
    for private in (str(e.cwd), "outside", ".env", "private.py", "auth/config.py"):
        assert private not in output


def test_old_digests_excluded_paths_and_missing_evidence(e):
    e.register(e.cwd, "demo")
    e.cfg.allowed_projects["demo"].exclude = ["private/*"]
    now = time.time() - 10
    save(
        e,
        changed=["private/auth/config.py", "main.py"],
        tests=[{"at": now, "exit": 0, "revision": "b" * 64}],
        tested="b" * 64,
    )
    save(
        e,
        task_id="b" * 32,
        result_revision="d" * 64,
        changed=["main.py"],
        status="RUNNING",
    )
    save(
        e,
        task_id="c" * 32,
        status="FAILED",
        changed=["main.py"],
        base_revision="0" * 40,
        tests=[{"at": now, "exit": 1, "revision": "e" * 64}],
    )
    [row] = lab_risk.project_risks(e, "demo")
    assert not row["signals"]
    assert row["checks"]["revision_tests"] == "NOT_RUN"
    assert row["checks"]["dependents"] == "UNKNOWN"
    assert row["checks"]["test_coverage"] == "UNKNOWN"


@host
@run
async def test_real_review_test_evidence_keeps_gate_state(e):
    with patch.object(runtime, "invoke", fix):
        task = await submit(e)
    key = task["task_id"]
    [before] = lab_risk.project_risks(e, "demo")
    assert before["checks"]["revision_tests"] == "NOT_RUN"
    checks = await e.test(key)
    [after] = lab_risk.project_risks(e, "demo")
    assert checks["exit"] == 0
    assert after["checks"]["revision_tests"] == "PASSED"
    assert after["result_digest"] == checks["revision"] == before["result_digest"]
    assert after["requires_independent_review"] is True
    saved = e.task(key)
    assert saved["status"] == "REVIEW_PENDING" and saved.get("approval") is None


def entry(text):
    import base64

    return ["100644", base64.b64encode(text.encode()).decode()]


def test_python_projection_rechecks_scope_and_binding(e):
    from worker import dispatch

    e.register(e.cwd, "demo")
    task = save(e, changed=["public.py", "private.py"])
    counts = dict.fromkeys(lab_risk.FIELDS, 0)
    lab_risk.attach(
        task,
        [
            [0, counts | {"added": 2}],
            [1, counts | {"modified": 1, "public_changed": 1}],
        ],
    )
    e.db.execute(
        "UPDATE jobs SET body=? WHERE id=?", (json.dumps(task), task["task_id"])
    )
    [first] = lab_risk.project_risks(e, "demo")
    assert first["python"]["files"] == 2
    assert "PYTHON_PUBLIC_DECLARATION_CHANGED" in first["signals"]
    e.cfg.allowed_projects["demo"].exclude = ["private.py"]
    [restricted] = lab_risk.project_risks(e, "demo")
    assert restricted["python"] == counts | {
        "files": 1,
        "visible": 1,
        "added": 2,
        "partial": False,
    }
    assert "PYTHON_PUBLIC_DECLARATION_CHANGED" not in restricted["signals"]
    assert lab_risk.projection(task, set()) is None
    for changes in (
        {"changed": ["private.py", "public.py"]},
        {"task_id": "b" * 32},
        {"result_revision": "a" * 64},
        {"base_hash": "c" * 64},
        {"base_revision": "f" * 40},
        {"branch": "other"},
        {"repository_id": "changed"},
        {"root": "/other"},
        {"project": "elsewhere"},
        {"cleaned": True},
    ):
        assert lab_risk.projection(task | changes, {"public.py"}) is None
    for rows in (
        [[0, counts | {"modified": True}]],
        [[0, counts | {"added": "path"}]],
        [[0, counts], [0, counts]],
        [[3, counts]],
        [["0", counts]],
        [[1, counts | {"public_removed": 2}]],
    ):
        lab_risk.attach(task, rows)
        assert lab_risk.projection(task, {"public.py", "private.py"}) is None
    dispatch.install(task, {"result_revision": "f" * 64})
    assert "review_python" not in task


@host
@run
async def test_real_python_delta_and_partial_coverage(e):
    task = save(e, changed=[])
    before = {
        "a.py": entry(
            "from .old import item\nclass Box:\n def work(self, x): return x\n def _local(self): pass\ndef lost(): pass\n"
        ),
        "b.py": entry("def code(): return 1\n"),
        "gone.py": entry("import gone\ndef _helper(): pass\n"),
    }
    after = {
        "a.py": entry(
            "import stuff\nclass Box:\n def work(self, x, *, y=1): return y\n def _local(self, x): pass\nasync def added(): pass\n"
        ),
        "b.py": entry("# a comment\ndef code( ):\n return 1\n"),
        "created.py": entry(
            "raise RuntimeError('never execute me')\ndef new(): pass\n"
        ),
        "broken.py": entry("def missing("),
        "repeated.py": entry("def twice(): pass\ndef twice(): pass\n"),
        "big.py": entry(" " * lab_risk.PAIR_BYTES),
        "ignored.md": entry("def unrelated(): pass\n"),
        "private.py": entry("def hidden(): pass\n"),
    }
    task["changed"] = trees.changed(before, after)
    exclude = ["private.py"]
    evidence = await lab_risk.capture(task, before, after, exclude)
    lab_risk.attach(task, evidence)
    row = lab_risk.assess(
        task, lab_risk.visible_changes(task, exclude, False), peers=[], now=time.time()
    )
    assert row["python"] == {
        "files": 4,
        "visible": 7,
        "partial": True,
        "added": 2,
        "removed": 2,
        "modified": 2,
        "public_changed": 1,
        "public_removed": 1,
        "imports_added": 1,
        "imports_removed": 2,
    }
    assert set(row["signals"]) == {
        "PYTHON_PUBLIC_DECLARATION_CHANGED",
        "PYTHON_IMPORTS_CHANGED",
        "INCOMPLETE_CHANGE_EVIDENCE",
    }
    assert row["checks"]["changed_symbols"] == "OBSERVED"
    assert row["checks"]["source_dependencies"] == "IMPORTS_CHANGED"
    assert row["checks"]["api_compatibility"] == "UNKNOWN"
    for hidden in ("Box", "stuff", "work", "private.py", "a.py", "never execute"):
        assert hidden not in json.dumps([row, evidence])


@run
async def test_comparison_budgets_and_bad_reply(e):
    task = save(e, changed=[])
    data = {f"{n:02}.py": entry("#") for n in range(50)}
    data["private.py"] = entry("DO_NOT_PASS")
    rows = dict.fromkeys(lab_risk.FIELDS, 0)

    def compare(pairs):
        assert len(pairs) == lab_risk.MAX_PAIRS
        assert all(pair == ["", entry("#")[1]] for pair in pairs)
        return [rows] * len(pairs)

    with patch.object(lab_risk, "compare", side_effect=compare):
        evidence = await lab_risk.capture(task, {}, data, ["private.py"])
        assert len(evidence) == lab_risk.MAX_PAIRS
    large = {f"{n}.py": entry("a" * 120000) for n in range(12)}
    with patch.object(lab_risk, "compare", return_value=[]) as parser:
        assert await lab_risk.capture(task, {}, large, ()) is None
        assert len(parser.call_args.args[0]) == 4
    with patch.object(lab_risk, "compare", return_value=[{"added": "unsafe"}]):
        assert await lab_risk.capture(task, {}, {"x.py": entry("")}, ()) is None


async def api_edit(cfg, folder, prompt, sid, execute):
    reply = await execute("sed -i 's/add(a,b)/add(a,b,c=0)/;1i import math' app.py")
    assert reply["code"] == 0
    return "a1", {"summary": "Changed declaration"}, 123


@host
@run
async def test_terminal_tool_edit_and_refresh(e):
    from .test_file_view import commit

    with patch.object(runtime, "invoke", api_edit):
        task = await submit(e, paths=["app.py"])
    key = task["task_id"]
    saved = e.task(key)
    assert saved["status"] == "REVIEW_PENDING"
    with (
        patch.object(e, "data", side_effect=AssertionError),
        patch.object(lab_risk, "compare", side_effect=AssertionError),
    ):
        [row] = lab_risk.project_risks(e, "demo")
    assert row["python"]["public_changed"] == row["python"]["imports_added"] == 1
    assert saved == e.task(key)
    (e.cwd / "independent.py").write_text("value=2\n")
    commit(e.cwd)
    await e.refresh(key)
    [updated] = lab_risk.project_risks(e, "demo")
    assert row["result_digest"] != updated["result_digest"]
    assert updated["python"] == row["python"]
    now = e.task(key)
    assert now["review_python"]["binding"] != saved["review_python"]["binding"]
    assert now["tested"] is now["approval"] is now["reviewed"] is None
    assert now["cursor"] == 0 and now["status"] == "REVIEW_PENDING"


@host
@run
async def test_failed_reader_never_blocks_or_approves(e):
    import subprocess

    with (
        patch.object(runtime, "invoke", fix),
        patch.object(
            lab_risk, "compare", side_effect=subprocess.TimeoutExpired("reader", 5)
        ),
    ):
        task = await submit(e)
    [row] = lab_risk.project_risks(e, "demo")
    assert "python" not in row and row["checks"]["changed_symbols"] == "UNKNOWN"
    assert task["status"] == "REVIEW_PENDING" and row["requires_independent_review"]


@host
@run
async def test_takeover_compares_against_original_base(e):
    from .test_system import pages

    async def midway(cfg, folder, prompt, sid, execute):
        await execute("sed -i '1i import math' app.py")
        raise runtime.Failure("quota")

    with patch.object(runtime, "invoke", midway):
        task = await submit(e)
    key = task["task_id"]
    pages(e, key)
    await e.takeover(key, "sed -i 's/a-b/a+b/' app.py")
    [row] = lab_risk.project_risks(e, "demo")
    assert row["python"]["imports_added"] == row["python"]["modified"] == 1
    assert row["python"]["public_changed"] == 0
    assert row["checks"]["revision_tests"] == "NOT_RUN"
    assert row["requires_independent_review"]


def test_replaced_repository_cannot_inherit_signals(e):
    e.register(e.cwd, "demo")
    task = save(e, changed=["app.py"])
    lab_risk.attach(task, [[0, dict.fromkeys(lab_risk.FIELDS, 0) | {"added": 1}]])
    e.db.execute(
        "UPDATE jobs SET body=? WHERE id=?", (json.dumps(task), task["task_id"])
    )
    assert lab_risk.project_risks(e, "demo")[0]["python"]["added"] == 1
    marker = e.cwd / ".git"
    marker.rename(e.cwd / "previous")
    marker.mkdir()
    assert not lab_risk.project_risks(e, "demo")


@host
@run
async def test_near_deadline_preserves_real_review_submission(e):
    import asyncio

    e.cfg.task_timeout = 5

    async def late(cfg, folder, prompt, sid, execute):
        result = await fix(cfg, folder, prompt, sid, execute)
        await asyncio.sleep(2.1)
        return result

    with (
        patch.object(runtime, "invoke", late),
        patch.object(lab_risk, "compare", side_effect=AssertionError),
    ):
        task = await submit(e)
    assert task["status"] == "REVIEW_PENDING" and "review_python" not in task
    assert task["attempts"][-1]["delivery"] == "RETURNED"
    assert task["result_revision"] != task["base_hash"] and not task["approval"]


@host
@run
async def test_invalid_takeover_scope_never_reaches_parser(e):
    import pytest

    from .test_system import pages

    async def fail(*args):
        raise runtime.Failure("quota")

    with patch.object(runtime, "invoke", fail):
        task = await submit(e, paths=["app.py"])
    key = task["task_id"]
    pages(e, key)
    with (
        patch.object(lab_risk, "compare", side_effect=AssertionError),
        pytest.raises(ValueError, match="outside assigned paths"),
    ):
        await e.takeover(key, "echo 'print(12)' > other.py")
    assert e.task(key)["result_revision"] == task["result_revision"]


def test_soft_budget_preserves_completed_file_before_hard_timeout():
    from worker import syntax_reader

    with patch.object(syntax_reader.time, "monotonic", side_effect=[0, 0.1, 0.7]):
        first, second = syntax_reader.review_batch(
            [["", entry("def first(): pass")[1]], ["", ""]]
        )
    assert first["added"] == 1 and second is None

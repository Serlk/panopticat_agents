"""Static shapes and isolated, revision-bound review projections on synthetic repos."""

import ast
import json
from unittest.mock import patch

import pytest

from worker import lab_risk, python_calls, runtime, trees

from .test_lab_risk import save
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run, submit


def raw(text):
    return trees.encode(text.encode())[1]


def comparison(
    old,
    new,
    caller,
    *,
    provider="api.py",
    path="caller.py",
    previous=None,
    ambiguous=(),
):
    pairs = [[raw(old), raw(new)]]
    context = {
        "names": [provider],
        "consumers": [],
        "partial": False,
        "ambiguous": ambiguous,
    }
    rows = [{"public_changed": 1}]
    if previous is None:
        context["consumers"].append([path, raw(caller)])
    else:
        pairs.append([raw(previous), raw(caller)])
        context["names"].append(path)
        rows.append({"public_changed": 0})
    return python_calls.assess(pairs, rows, context, float("inf"))


OLD = "def calc(n=1): return n"
NEW = "def calc(n,/,*,mode): return n"


@pytest.mark.parametrize(
    ("spec", "args", "keys", "accepts"),
    [
        ("x,y=0", 1, [], True),
        ("x,y=0", 1, ["x"], False),
        ("x,y=0", 0, ["x"], True),
        ("x,/,**kw", 0, ["x"], False),
        ("x=1,/,**kw", 0, ["x"], True),
        ("x,/,**kw", 1, ["x"], True),
        ("x=1,/,**kw", 2, [], False),
        ("x,*items,flag,limit=3", 2, [], False),
        ("x,*items,flag,limit=3", 4, ["flag"], True),
        ("x,*,a", 1, ["b"], False),
        ("*,mode=None", 0, [], True),
        ("**kw", 0, ["mode"], True),
        ("", 0, ["extra"], False),
        ("x=raises_if_evaluated()", 0, [], True),
    ],
)
def test_argument_binding(spec, args, keys, accepts):
    fn = ast.parse(f"def calc({spec}): pass").body[0]
    assert python_calls.accepts(python_calls.signature(fn), args, keys) is accepts


@pytest.mark.parametrize(
    ("file", "path", "caller"),
    [
        ("api.py", "caller.py", "from api import calc as run\nrun(n=1)"),
        ("pkg/api.py", "caller.py", "import pkg.api as x\nx.calc(2)"),
        ("pkg/api.py", "pkg/tool.py", "from .api import calc\ncalc()"),
        ("pkg/api.py", "pkg/tools/job.py", "from ..api import calc as k\nk()"),
        ("pkg/api.py", "caller.py", "import pkg.api\npkg.api.calc()"),
        ("pkg/api.py", "pkg/__init__.py", "from .api import calc as c\nc()"),
        (
            "api.py",
            "test.py",
            "import api\nclass Test:\n def check(self): assert api.calc(1)==1",
        ),
    ],
)
def test_static_consumers(file, path, caller):
    row = comparison(OLD, NEW, caller, provider=file, path=path)
    assert row == {
        "files": 2,
        "callers": 1,
        "checked": 1,
        "conflicts": 1,
        "uncertain": 0,
        "partial": False,
    }


@pytest.mark.parametrize(
    "caller",
    [
        "from api import calc as apply\ndef f(apply): apply(1)",
        "import api as a\ndef f():\n a = other\n a.calc(1)",
        "from api import calc\nobj.calc(1)",
        "from api import calc\ncalc=other\ncalc(1)",
        "from api import calc\nif enabled: calc=other\ncalc(1)",
        "from api import calc\nfrom unknown import *\ncalc(1)",
        "from api import calc\n[x() for x in many]",
        "from api import calc\ndef f():\n global calc\n calc=other\ncalc(2)",
        "import api\napi.calc=other\napi.calc(1)",
        "from other.api import calc\ncalc()",
        "from api import calc\ncalc(*items)\ncalc(**keys)",
        "from api import calc\ncalc(1,mode='a')\ncalc(unrelated=3)",
        "from api import calc\ncalc(1,n=3)",
        "if available:\n from api import calc\ncalc(1)",
        "from api import calc\n(lambda calc: calc(1))(other)",
    ],
)
def test_shadowed_dynamic_and_preexisting_errors(caller):
    row = comparison(OLD, NEW, caller)
    assert row["conflicts"] == row["checked"] == 0


def test_new_shape_not_charged_to_previous_api():
    caller = "from api import calc\ncalc(1)\ncalc(1)\ncalc(n=3)\ncalc(*args)"
    row = comparison(OLD, NEW, caller, previous="from api import calc\ncalc(2)")
    assert row["checked"] == row["conflicts"] == 1 and row["uncertain"] == 3
    assert comparison(OLD, "@wrap\n" + NEW, caller) is None
    assert comparison(OLD, NEW, caller, ambiguous=["api.py"]) is None
    row = comparison(OLD, "def calc(n=1,mode=True): return n", caller)
    assert row["checked"] == 3 and row["conflicts"] == 0 and row["uncertain"] == 1
    row = comparison(OLD + "\ncalc()", NEW + "\ncalc()", "pass")
    assert row["checked"] == row["conflicts"] == 1


async def breaking_edit(cfg, folder, prompt, sid, execute):
    answer = await execute("sed -i 's/add(a,b)/add(a,b,*,unit)/;1i import math' app.py")
    assert answer["code"] == 0
    return "a1", {"summary": "Changed public arguments"}, 100


@host
@run
async def test_real_call_review_and_revocation(e):
    with patch.object(runtime, "invoke", breaking_edit):
        task = await submit(e, paths=["app.py", "test_app.py"])
    assert task["status"] == "REVIEW_PENDING"
    key = task["task_id"]
    [row] = lab_risk.project_risks(e, "demo")
    assert row["calls"] == {
        "files": 2,
        "callers": 1,
        "checked": 1,
        "conflicts": 1,
        "uncertain": 0,
        "partial": False,
    }
    assert row["checks"]["api_compatibility"] == "POSSIBLE_BREAK"
    assert row["checks"]["source_dependencies"] == "STATIC_CALLS"
    assert "PYTHON_ARGUMENT_CONFLICT" in row["signals"]
    for hidden in ["app.py", "test_app", "add(", "unit", "math"]:
        assert hidden not in json.dumps([row, task["review_python"]])
    assert e.task(key) == task
    assert row["requires_independent_review"] and not task["approval"]
    e.cfg.allowed_projects["demo"].exclude = ["test_app.py"]
    [narrow] = lab_risk.project_risks(e, "demo")
    assert narrow["checks"]["api_compatibility"] == "UNKNOWN" and "calls" not in narrow
    assert "PYTHON_ARGUMENT_CONFLICT" not in narrow["signals"]
    e.cfg.allowed_projects["demo"].exclude = []
    check = await e.test(key)
    assert check["exit"] != 0 and check["revision"] == task["result_revision"]
    [result] = lab_risk.project_risks(e, "demo")
    assert result["checks"]["revision_tests"] == "FAILED"
    assert result["calls"] == row["calls"]
    assert e.task(key)["status"] == "REVIEW_PENDING"
    file = e.folder(key) / (task["result_revision"] + ".json")
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        e.data(e.task(key))
    [cleared] = lab_risk.project_risks(e, "demo")
    assert "calls" not in cleared and "python" not in cleared


@host
@run
async def test_sandbox_scope_limits_and_no_runtime(e):
    task = save(
        e,
        paths=["lib"],
        shared_scope=True,
        scope_policy=trees.digest([]),
        history_policy=trees.digest([]),
        changed=["lib/api.py"],
    )
    before = {
        "lib/api.py": trees.encode(OLD.encode()),
        "lib/test.py": trees.encode(
            b"raise RuntimeError('never run')\nfrom lib.api import calc\ncalc()"
        ),
        "elsewhere.py": trees.encode(b"from lib.api import calc\ncalc()"),
        "lib/bad.py": trees.encode(b"def invalid("),
    }
    after = before | {"lib/api.py": trees.encode(NEW.encode())}
    with patch.object(lab_risk, "compare", wraps=lab_risk.compare) as invoke:
        evidence = await lab_risk.capture(task, before, after, [])
    doc = invoke.call_args.args[0]
    assert {pair[0] for pair in doc["consumers"]} == {"lib/test.py", "lib/bad.py"}
    assert evidence["calls"]["conflicts"] == 1 and evidence["calls"]["partial"]
    lab_risk.attach(task, evidence)
    for modified in (
        task | {"paths": ["lib/api.py"]},
        task | {"result_revision": "1" * 64},
        task | {"base_hash": "2" * 64},
    ):
        row = lab_risk.assess(
            modified,
            {"lib/api.py"},
            peers=[],
            now=0,
            call_policy=lab_risk.call_scope(modified, [], False),
        )
        assert "calls" not in row
    with patch.object(lab_risk, "compare", side_effect=AssertionError):
        assert (
            await lab_risk.capture(task | {"read_index": True}, before, after, [])
            is None
        )
    assert isinstance(
        await lab_risk.capture(task | {"paths": ["lib/api.py"]}, before, after, []),
        list,
    )
    assert isinstance(
        await lab_risk.capture(task, before, after, ["lib/test.py"]), list
    )


def test_tampered_reader_output_and_input_limit():
    valid = {
        "files": 1,
        "callers": 1,
        "checked": 1,
        "conflicts": 0,
        "uncertain": 0,
        "partial": False,
    }
    assert lab_risk.valid_calls(valid)
    for fields in (
        {"checked": True},
        {"conflicts": 2},
        {"unknown": 1},
        {"callers": 2},
        {"partial": "yes"},
        {"checked": 3000},
        {"files": 0},
    ):
        assert not lab_risk.valid_calls(valid | fields)
    task = {"history_binding": "x", "history_policy": trees.digest([])}
    files = {f"{i}.py": trees.encode(b"pass") for i in range(60)}
    payload = lab_risk.review_input(task, files, files, [], False, [], [], 100000)
    assert len(payload["consumers"]) == lab_risk.MAX_CONSUMERS and payload["partial"]
    payload = lab_risk.review_input(task, files, files, [], False, [], [], 8)
    assert len(payload["consumers"]) == 1 and payload["partial"]


def test_package_attribute_not_a_proven_submodule():
    row = comparison(
        OLD, NEW, "from pkg import api\napi.calc(1)", provider="pkg/api.py"
    )
    assert row["checked"] == row["conflicts"] == 0


@pytest.mark.parametrize("count", [2048, 2049])
def test_one_frequent_shape_preserves_prefix(count):
    row = comparison(OLD, NEW, "from api import calc\n" + "calc(1)\n" * count)
    assert row["checked"] == row["conflicts"] == 2048
    assert row["partial"] == (count > 2048)
    assert lab_risk.valid_calls(row)


def test_import_must_precede_direct_module_call():
    row = comparison(OLD, NEW, "calc(1)\nfrom api import calc\ncalc(2)")
    assert row["checked"] == row["conflicts"] == 1


def test_changes_to_import_binding_do_not_link_different_targets():
    row = comparison(
        OLD,
        NEW,
        "from api import calc as x\nx(1)",
        previous="from older import calc as x\nx(1)",
    )
    assert row["checked"] == row["conflicts"] == 0 and row["uncertain"] == 1

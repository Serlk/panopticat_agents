"""Mechanics only. Disposable Git, synthetic labels and no remote requests."""

import json
from unittest.mock import patch

import pytest

from worker import briefing, strata, strata_access, trees
from worker import strata_trial as trial

from .test_file_view import commit
from .test_strata import grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


def corpus(e):
    e.register(e.cwd, "demo")
    grant(e)
    files = {
        path: []
        for path in ["prices.py", "cashier.py", "tests/test_prices.py", "manual.md"]
    }
    cases, labels = [], {}
    for i in range(24):
        name = f"subtotal_{i:02d}"
        parts = [
            f"def {name}(qty, cost):\n    return qty + cost\n",
            f"def sell_{i:02d}(qty):\n    return {name}(qty, 42)\n",
            f"def test_receipt_{i:02d}():\n    assert {name}(3, 5) == 15\n",
        ]
        for path, chunk in zip(files, parts, strict=False):
            files[path].append(chunk)
        files["manual.md"].append(f"# {name} example\nHow to check {name} pricing\n")
        key = f"q{i}"
        cases.append(
            {
                "id": key,
                "query": f"Check {name} pricing"
                if i % 2
                else f"Проверь {name} и тесты",
            }
        )
        labels[key] = {
            "no_answer": False,
            "relevant": [
                {"path": p, "line": 2 * i + 1, "grade": 3 if p == "prices.py" else 1}
                for p in list(files)[:3]
            ],
        }
    for i in range(6):
        cases.append({"id": f"n{i}", "query": f"missing{i}x"})
        labels[f"n{i}"] = {"no_answer": True, "relevant": []}
    for path, text in files.items():
        dest = e.cwd / path
        dest.parent.mkdir(exist_ok=True)
        dest.write_text("".join(text))
    (e.cwd / "linked.py").symlink_to("prices.py")
    (e.cwd / "id_secret.py").write_text("never = 1")
    commit(e.cwd)
    sample = trial.Sample(
        protocol=trial.PROTOCOL,
        project="demo",
        revision=trees.head(e.cwd),
        paths=list(files),
        cases=cases,
    )
    return sample, labels


def control(header, labels):
    return trial.Control.model_validate(
        {
            "plan": header["plan"],
            "provenance": {
                "origin": "user_provided",
                "license": "synthetic-fixture",
                "judgment": "objective",
                "rights_verified": True,
                "consent": True,
                "purpose": "evaluation",
                "source_sha256": header["sample_sha256"],
            },
            "judgments": labels,
        }
    )


@host
def test_replay_is_blind_pinned_and_numeric(e):
    sample, labels = corpus(e)
    with patch.object(strata.Client, "request", side_effect=AssertionError):
        data = trial.replay(e, sample)
        header, runs, _ = data
        judged = control(header, labels)
        report = trial.assess(*data, judged)
        (e.cwd / "prices.py").write_text("DO_NOT_SEND_THE_CORRECTED_ANSWER = 1")
        changed = trial.replay(e, sample)
    assert changed[0]["plan"] == header["plan"]
    assert report["model_calls"] == 0 and report["positive_cases"] == 24
    assert report["negative_cases"] == 6
    for side in ("cold", "baseline", "candidate"):
        assert report[side]["all_latency_ms"]["samples"] == 30
        assert report[side]["negative_nonempty"] == 0
        assert report[side]["all_anchors_wilson95"] is None
    assert report["cold"]["all_anchors"] == 0
    assert report["candidate"]["all_anchors"] == 24
    assert all(
        0 <= r.context_bytes <= 760 for run in runs.values() for r in run.values()
    )
    output = json.dumps(report, ensure_ascii=False)
    assert all(
        text not in output
        for text in ("prices.py", "subtotal", "Проверь", "DO_NOT_SEND", "q12")
    )
    assert (e.cwd / "prices.py").read_text().startswith("DO_NOT_SEND")
    assert not e.all()
    changed_labels = judged.model_copy(deep=True)
    changed_labels.judgments["q0"].relevant[0].grade = 1
    other = trial.assess(*changed, changed_labels)
    assert (
        report["control_sha256"] != other["control_sha256"]
        and other["plan"] == report["plan"]
    )
    assert all(
        runs[key][arm].ids == changed[1][key][arm].ids
        for key in runs
        for arm in trial.ARMS
    )


@host
def test_refuse_stale_incomplete_or_forged_control(e):
    sample, labels = corpus(e)
    data = trial.replay(e, sample)
    for change in (
        "plan",
        "provenance",
        "missing",
        "invalid",
        "duplicate",
        "no_answer",
    ):
        bad = control(data[0], labels)
        first = bad.judgments["q0"]
        if change == "plan":
            bad.plan = "0" * 64
        elif change == "provenance":
            bad.provenance.source_sha256 = "1" * 64
        elif change == "missing":
            bad.judgments.pop("n2")
        elif change == "invalid":
            first.relevant[0].line = 9999
        elif change == "duplicate":
            first.relevant.append(first.relevant[0])
        else:
            first.no_answer = True
        with pytest.raises(ValueError):
            trial.assess(*data, bad)
    (e.cwd / "app.py").write_text("x=2\n")
    commit(e.cwd)
    with pytest.raises(ValueError, match="revision"):
        trial.replay(e, sample)


@host
def test_scope_and_grants_checked_before_and_after_selection(e):
    sample, _ = corpus(e)
    for path in (
        "../prices.py",
        "id_secret.py",
        "linked.py",
        "absent.py",
        ".env",
        "AGENTS.md",
    ):
        with pytest.raises(ValueError):
            trial.replay(e, sample.model_copy(update={"paths": [path]}))
    e.cfg.allowed_projects["demo"].exclude = ["cashier.py"]
    with pytest.raises(ValueError):
        trial.replay(e, sample)
    e.cfg.allowed_projects["demo"].exclude = []
    original = trial.snapshot

    def revoke(*args):
        taken = original(*args)
        e.providers.save("strata-root/demo", revoked=True)
        return taken

    with patch.object(trial, "snapshot", side_effect=revoke), pytest.raises(ValueError):
        trial.replay(e, sample)
    with (
        patch.object(strata_access, "index", side_effect=AssertionError),
        pytest.raises(ValueError),
    ):
        trial.replay(e, sample)


@host
def test_cli_readonly_and_errors_are_private(e, tmp_path, monkeypatch, capsys):
    sample, labels = corpus(e)
    path = tmp_path / "inputs.json"
    truth = tmp_path / "control.json"
    path.write_text(sample.model_dump_json())
    monkeypatch.chdir(e.cwd)
    flags = [str(path), "--attest-independent-rights"]
    with patch("worker.policy.load", return_value=e.cfg):
        trial.main(flags)
        header = json.loads(capsys.readouterr().out)
        judgment = control(header, labels)
        truth.write_text(judgment.model_dump_json())
        trial.main(flags + ["--control", str(truth)])
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "OFFLINE_ONLY" and header["plan"] == report["plan"]
        judgment.provenance.consent = False
        truth.write_text(judgment.model_dump_json())
        with pytest.raises(SystemExit):
            trial.main(flags + ["--control", str(truth)])
        emitted = capsys.readouterr()
        assert (
            not emitted.out
            and "subtotal" not in emitted.err
            and str(path) not in emitted.err
        )
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            trial.main(flags)


def test_refuse_duplicate_questions_extra_fix_and_untrusted_files(tmp_path):
    cases = [{"id": f"t{i}", "query": f"find symbol{i}"} for i in range(30)]
    obj = {
        "project": "demo",
        "protocol": trial.PROTOCOL,
        "revision": "a" * 40,
        "paths": ["a.py"],
        "cases": cases,
    }
    trial.Sample.model_validate(obj)
    for bad in (
        obj | {"fix": "private"},
        obj | {"cases": cases[:-1]},
        obj | {"cases": cases + [cases[0]]},
        obj | {"cases": cases + [{"id": "other", "query": " FIND   SYMBOL1 "}]},
    ):
        with pytest.raises(ValueError):
            trial.Sample.model_validate(bad)
    source = tmp_path / "data"
    source.write_text(json.dumps(obj))
    link = tmp_path / "alias"
    link.symlink_to(source)
    with pytest.raises(ValueError):
        trial.read(link, trial.Sample)
    source.write_text('{"project":"other",' + json.dumps(obj)[1:])
    with pytest.raises(ValueError):
        trial.read(source, trial.Sample)


def test_candidate_does_not_infer_edges_for_ambiguous_names():
    rows = [
        {
            "path": path,
            "line": 1,
            "end_line": 2,
            "text": "collect",
            "symbol": "collect",
            "kind": "code",
            "refs": [],
        }
        for path in ("a.py", "b.py")
    ]
    baseline = briefing.pack(briefing.rank(rows, "find collect"), 8, 760)
    for arm in trial.ARMS:
        assert trial.select(rows, "find collect", arm) == baseline


@host
def test_cold_pool_matches_real_worker_navigation(e):
    import time

    sample, _ = corpus(e)
    root = e.read_project(sample.project)
    header, runs, _ = trial.replay(e, sample)
    index = strata_access.index(root, sample.revision, sample.paths)
    for case in (sample.cases[0], sample.cases[1], sample.cases[-1]):
        reuse, rows = briefing.inspect_files(
            {"paths": sample.paths, "read_index": True},
            root,
            index,
            e.cfg.bound,
            False,
            case.query,
            {},
            {},
            time.monotonic() + 15,
        )
        assert not reuse and len({r["path"] for r in rows}) <= 2
        expected = briefing.pack(
            briefing.rank(rows, case.query), header["k"], header["navigation_bytes"]
        )
        assert [trial.identity(r) for r in expected] == runs[case.id]["cold_text"].ids


@pytest.mark.parametrize("kind", ["sample", "control"])
def test_schema_never_needs_daemon_or_files(kind, capsys):
    with patch("worker.policy.load", side_effect=AssertionError):
        trial.main(["--schema", kind])
        schema = json.loads(capsys.readouterr().out)
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        with pytest.raises(SystemExit):
            trial.main(["file.json"])

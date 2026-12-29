"""Paired Chromium against an isolated Panopticat service and synthetic Git repo."""

import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import uvicorn
from worker import center

from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")

    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.register(engine.cwd, "demo")
        from unittest.mock import patch

        from .test_lab_metrics import sample_environment, task
        from .test_lab_plugins import publish
        from .test_system import job

        # Actual isolated review and integration with a deterministic test adapter.
        await publish(engine)
        from worker import lab_evaluation, lab_factory, skill_evidence

        from .test_lab_evaluation import sample, stage, who

        args, digest = await stage(engine)
        raw = sample(engine)
        await lab_evaluation.run(*args, *who, raw, shadow=True)
        lab_factory.decide(*args, digest, "activate")
        await lab_evaluation.run(*args, *who, raw)

        # Additional ledger rows simulate historical metrics without new jobs.
        with patch.object(engine, "start"):
            for number in (2, 4):
                submitted = engine.submit(job())
                row = engine.get(submitted["task_id"])
                entry = task(engine, number)
                if number == 2:
                    entry["attempts"][0].update(
                        environment_schema=1,
                        execution_env=sample_environment(),
                        assigned_model="UNKNOWN",
                        model="UNKNOWN",
                        request_model="gpt-0-fixture",
                        request_count=1,
                    )
                entry["task_id"] = entry["decision"]["task"] = row["task_id"]
                entry["decision"]["repository"] = row["repository_id"]
                if number == 4:
                    entry["history"].insert(0, [10, "RUNNING", ""])
                    entry["iterations"] = 1
                    entry["complexity"] = "large"
                synthetic = row | entry
                if number == 2:
                    # Synthetic prompt evidence on the existing historical fixture.
                    selected = {"test-fixture": "b" * 64}
                    synthetic["profile"] = dict(row["profile"], codex_selected=selected)
                    synthetic["reviewed"] = entry["result_revision"]
                    synthetic["attempts"][0].update(
                        profile_version=row["profile"]["version"],
                        assigned_base=entry["base_revision"],
                        inspection={
                            "selected": list(selected),
                            "skills_read": [],
                            "prompt_skills": list(selected),
                            "files_read": {},
                            "static_read": False,
                        },
                    )
                    skill_evidence.begin(synthetic, selected)
                synthetic = engine.save(synthetic)
                if number == 2:
                    from .test_p100_costs import measured

                    measured(engine, synthetic)
                    for tick in range(45):
                        engine.emit("TASK_QUEUED", synthetic, at=50 + tick)
                    engine.emit(
                        "FALLBACK_ACTIVATED",
                        synthetic,
                        at=95,
                        payload={"from": "kimi", "to": "codex"},
                    )
        # A separate, explicitly registered repository for the period comparison.
        engine.daemon = True
        # Separate real task, so the existing timeline fixtures retain their positions.
        from worker import runtime

        from .test_python_calls import breaking_edit

        review = engine.cwd.parent / "risk-check"
        shutil.copytree(engine.cwd, review)
        engine.cfg.allowed_projects["risk-check"] = engine.cfg.allowed_projects[
            "demo"
        ].model_copy(update={"path": str(review)})
        engine.register(review, "risk-check")
        with patch.object(runtime, "invoke", breaking_edit):
            request = job(paths=["app.py", "test_app.py"]).model_copy(
                update={"project": "risk-check"}
            )
            key = engine.submit(request)["task_id"]
            await engine.live[key]
            pending = engine.get(key)
        assert pending["status"] == "REVIEW_PENDING" and pending["review_python"]

        # Synthetic failure and a separately recorded manual retry in reverse
        # storage order. Only the second row has an integration decision.
        with patch.object(engine, "start"):
            for stage_number in (2, 4):
                submitted = engine.submit(
                    job().model_copy(update={"project": "risk-check"})
                )
                row = engine.get(submitted["task_id"])
                entry = task(
                    engine, stage_number, project="risk-check", root=str(review)
                )
                entry["task_id"] = entry["decision"]["task"] = row["task_id"]
                entry["decision"]["repository"] = row["repository_id"]
                entry["attempts"][0].update(
                    assigned_model="fixture",
                    assigned_base=entry["base_revision"],
                    profile_version=1,
                    rag_assigned=True,
                    environment_schema=1,
                    execution_env=sample_environment(),
                )
                if stage_number == 2:
                    successor = row["task_id"]
                else:
                    entry.update(
                        created=1,
                        status="FAILED",
                        retry_id=successor,
                        decision=None,
                        approval=None,
                        commit=None,
                    )
                    entry["attempts"][0].update(at=3, end=8, failed=True)
                    entry["history"] = [[3, "RUNNING", ""], [8, "FAILED", ""]]
                engine.save(row | entry)

        sibling = engine.cwd.parent / "periods"
        shutil.copytree(engine.cwd, sibling)
        engine.cfg.allowed_projects["previous-periods"] = engine.cfg.allowed_projects[
            "demo"
        ].model_copy(update={"path": str(sibling)})
        engine.register(sibling, "previous-periods")
        from worker import trees

        from .test_file_view import commit
        from .test_profiles import put

        adr = sibling / "docs/adr/003.md"
        adr.parent.mkdir(parents=True)
        for number, body in enumerate(
            [
                "## Context\nprivate former paragraph\n## Alternatives\nAlternative body\n",
                "## Обоснование\nearlier sample\n## Alternatives\nAlternative body\n",
            ]
        ):
            adr.write_text(body)
            commit(sibling)
            put(
                engine,
                "previous-periods",
                text=f'knowledge=["docs/adr/003.md"]\nverified_revision="{trees.head(sibling)}"',
                version=number,
            )
        from .test_decision_evidence import integrate

        await integrate(
            engine,
            "previous-periods",
            version=2,
            body=(
                "# Fixture\n## Обоснование\n<script>window.adrInjected=true</script>\n## Alternatives\nAlternative body\n"
            ),
        )

        # The integration is sealed under the old ID. The browser only gets
        # the new project and must still open the exact independent check.
        engine.cfg.allowed_projects["periods"] = engine.cfg.allowed_projects.pop(
            "previous-periods"
        )
        engine.register(sibling, "periods")

        with patch.object(engine, "start"):
            for number, days in ((80, 40), (82, 10)):
                submitted = engine.submit(
                    job().model_copy(update={"project": "periods"})
                )
                row = engine.get(submitted["task_id"])
                entry = task(engine, number, project="periods", root=str(sibling))
                entry["task_id"] = entry["decision"]["task"] = row["task_id"]
                entry["decision"]["repository"] = row["repository_id"]
                entry["attempts"][0].update(
                    assigned_model="fixture",
                    assigned_base=entry["base_revision"],
                    profile_version=1,
                    rag_assigned=True,
                    environment_schema=1,
                    execution_env=sample_environment(),
                )
                stamp = int(time.time()) - days * 86400
                entry["created"] += stamp
                entry["decision"]["at"] += stamp
                entry["decision"]["test_at"] += stamp
                entry["tests"][0]["at"] += stamp
                entry["attempts"][0]["at"] += stamp
                entry["attempts"][0]["end"] += stamp
                entry["history"] = [
                    [at + stamp, state, note] for at, state, note in entry["history"]
                ] + [[stamp + 30, "APPLIED", ""]]
                engine.save(row | entry)
            # Exercise real rating and cleanup with two artificial source rows.
            from worker import supervision

            from .test_lab_periods import job as sample_read

            for number in (90, 91):
                item = engine.submit(
                    job(kind="analyze").model_copy(update={"project": "periods"})
                )
                row = engine.get(item["task_id"])
                entry = sample_read(number, int(time.time()) - 10 * 86400, 25)
                for k in (
                    "project",
                    "root",
                    "task_id",
                    "history_binding",
                    "history_policy",
                    "repository_id",
                    "operator_rating",
                ):
                    entry.pop(k, None)
                row.update(entry)
                engine.save(row)
                if number == 90:
                    supervision.rate(engine, row["task_id"], supervision.stamp(row), 1)
                with patch(
                    "worker.engine.time.time",
                    return_value=time.time()
                    + 86400 * (engine.cfg.workspace_retention + 1),
                ):
                    engine.cleanup(row["task_id"])
            # Separate category, two complete windows, deliberately shifted shares.
            from .test_displacement import attempt as sample_attempt
            from .test_lab_periods import shifted_jobs

            direct = [
                sample_read(20000 + i, 10 if i < 24 else 100, 110 if i < 24 else 60)
                for i in range(48)
            ]
            partial = [
                sample_read(30000 + i, 10 if i < 21 else 100, 90) for i in range(42)
            ]
            for failed in direct[-6:]:
                failed["status"] = "FAILED"
                failed["attempts"][0]["failed"] = True
            for example in shifted_jobs() + direct + partial:
                stamp = (
                    int(time.time()) - (40 if example["created"] < 100 else 10) * 86400
                )
                example.update(
                    created=stamp,
                    category="testing"
                    if int(example["task_id"], 16) >= 20000
                    else "documentation",
                    provider="auto",
                    mode="BALANCED",
                )
                example["attempts"][0].update(at=stamp + 1, end=stamp + 3)
                example["operator_rating"]["at"] = stamp + 4
                for field in (
                    "root",
                    "project",
                    "history_binding",
                    "history_policy",
                    "repository_id",
                ):
                    example[field] = row[field]
                if int(example["task_id"], 16) >= 30000:
                    example["category"] = "debugging"
                    if int(example["task_id"], 16) in (30000, 30021):
                        example["attempts"][0]["failed"] = True
                        example["attempts"].append(
                            sample_attempt("kimi", None, stamp + 5) | {"failed": True}
                        )
                        example.update(status="FAILED", owner="kimi")
                if example["task_id"] == f"{10061:032x}":
                    # Synthetic comparison on a historical fixture, no live request.
                    from worker import delivery, route_shadow

                    comparison = {}
                    route_shadow.observe(
                        comparison,
                        example,
                        [(0, "kimi"), (1, "codex")],
                        {
                            "kimi": {"recent_failure": True},
                            "codex": {"good": 3, "total": 3},
                        },
                        "codex",
                        [],
                    )
                    attempt = example["attempts"][0]
                    attempt["delivery"] = "RETURNED"
                    attempt["assignment_event"] = engine.emit(
                        "PROVIDER_ASSIGNED",
                        example,
                        at=stamp + 1,
                        payload={
                            "provider": "codex",
                            "attempt": 1,
                            "replay": delivery.evidence(example, "PREPARED")
                            | {
                                "assignment": delivery.assignment(example, 1),
                                "route": comparison,
                            },
                        },
                    )
                engine.db.execute(
                    "INSERT INTO jobs VALUES(?,?,?)",
                    (example["task_id"], "periods", json.dumps(row | example)),
                )
                if example["task_id"] in {f"{i:032x}" for i in (10000, 10060)}:
                    measured(engine, example)
        from .test_strata_costs import interrupted

        # A controlled disconnect after receiving synthetic, metered HTTP data.
        await interrupted(engine, prepare=False)
        engine.daemon = False
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        from worker import lab_release, lab_workloads

        from .lab_inference_pilot import TARGET, command, observation, signed_fixture
        from .test_lab_extract import train_fixture
        from .test_lab_inventory import keep
        from .test_lab_pilots import holdout, train_reranker
        from .test_lab_registry import seed

        comparison = await train_reranker(engine, serve=False)
        holdout(engine, 30)
        lab_release.evaluate(engine, "demo", comparison, "reference", 1)
        extract, _ = await train_fixture(engine)
        lab_release.evaluate(engine, "demo", extract, "control", 1)
        from .test_lab_paired import QUALITY_OPTIONS, another, cli

        _, first = await signed_fixture(engine, Path(tmp))
        pair_request = await another(engine, first["id"])
        paired = await asyncio.to_thread(cli, Path(tmp), pair_request, *QUALITY_OPTIONS)
        assert paired.returncode == 0
        from .test_lab_release import assess, classifier_fixture

        category, *_ = await classifier_fixture(engine, "classification", "89" * 16)
        assess(engine, category, "external")
        seed(engine)
        keep(engine)
        if os.environ.get("LAB_TEST_RUNTIME"):
            from worker import lab_lora_env

            from .test_lab_distill import dataset, register_fixture
            from .test_lab_dpo import preference_fixture
            from .test_lab_lora import setup

            lab_lora_env.RUNTIME = Path(os.environ["LAB_TEST_RUNTIME"])
            engine.cfg.task_timeout = 90
            _, source = setup(engine, name="arithmetic-pairs")
            preference_fixture(engine, source)
            teacher = register_fixture(engine, source)
            dataset(engine, source, teacher, dense=True)
        from .test_lab_restore import observe

        observe(engine)
        reservation = lab_workloads.reserve(engine, "RENDERING")
        from worker import strata_lease

        from .test_strata_mode import make

        # A separate, simulated node whose request lost its connection.
        make(engine)
        with strata_lease.Attempt(engine, "other", "secret-other-task").own() as owner:
            owner.sending(None)
        previous = {row[0] for row in engine.db.execute("SELECT id FROM lab_runs")}
        engine.daemon = True
        app = center.app_for(engine, ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        )
        runner = asyncio.create_task(server.serve())
        process = None
        try:
            while not server.started and not runner.done():
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            process = await asyncio.create_subprocess_exec(
                "node",
                "check-lab.mjs",
                str(port),
                cwd=ui,
                stdout=asyncio.subprocess.PIPE,
                env=os.environ,
            )
            for role in ("control",):
                code = (
                    (await asyncio.wait_for(process.stdout.readline(), 80))
                    .decode()
                    .strip()
                )
                assert code, "browser pairing code missing"
                engine.pair({"code": code, "role": role})
            assert (
                await asyncio.wait_for(process.stdout.readline(), 40)
            ).strip() == b"release-test-reservation"
            lab_workloads.unreserve(engine, reservation)
            # Exercise the live feed across two real local slot transitions.
            # No transport, model or remote node is invoked.
            for provider in ("p100", "strata"):
                with engine.consultation_slot("demo", provider) as admitted:
                    assert admitted
                    line = await asyncio.wait_for(process.stdout.readline(), 35)
                    assert line.strip() == f"release-{provider}-bridge".encode()
            from worker import lab_registry as reg

            # Record from a fresh owner CLI after the browser has drawn the
            # initial card. Neither JavaScript nor REST supplies measurements.
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), 45)
                assert line, "missing benchmark request"
                if line.strip() == b"record-test-benchmark":
                    break
                print(line.decode().strip())
            result = await asyncio.to_thread(
                command,
                Path(tmp),
                "record-request",
                reg.encode([observation(TARGET, i) for i in range(8)]),
            )
            assert result.returncode == 0
            if os.environ.get("LAB_TEST_RUNTIME"):
                from worker import adapter_trial

                from .test_adapter_trial import control

                while True:
                    line = await asyncio.wait_for(process.stdout.readline(), 85)
                    assert line, "missing adapter signal"
                    if line.strip() == b"LoRA isolated CPU adapter verified":
                        break
                    print(line.decode().strip())
                job = next(
                    m["id"]
                    for m in reg.entries(engine, reg.scope(engine, "demo"), "model")
                    if m["architecture"] == "lora"
                )
                receipt = adapter_trial.register(engine, "demo", job, *control(source))
                await adapter_trial.run(engine, "demo", receipt["digest"])
            output, _ = await asyncio.wait_for(process.communicate(), 155)
            print(output.decode())
            assert process.returncode == 0
            # The browser retried a committed job after a lost response.
            # Verify the durable effect independently of both HTTP replies.
            starts = [
                (i, state)
                for i, state in engine.db.execute(
                    """SELECT id,status FROM lab_runs WHERE project='demo'
                    AND json_extract(body,'$.dataset')='fixture'
                    AND json_extract(body,'$.method')='linear'"""
                )
                if i not in previous
            ]
            assert len(starts) == 1 and starts[0][1] == "COMPLETED"
            print("Two confirmed starts, one completed training job in SQLite")
        finally:
            if process and process.returncode is None:
                process.terminate()
                await process.wait()
            server.should_exit = True
            await runner
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())

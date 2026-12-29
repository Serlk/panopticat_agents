"""Static arithmetic and metadata fixtures. No datasets or models are created."""

import json

import pytest

from worker import lab_preflight as preflight


@pytest.fixture
def spec():
    rights = {
        "owner": "fixture",
        "license": "MIT",
        "local_only": True,
        "consent": True,
        "expires": 10**10,
    }
    dataset = rights | {
        "source": "independent_owner",
        "format": "supervised_pairs",
        "rows": 20,
        "groups": 10,
    }
    return {
        "schema_version": 1,
        "method": "lora",
        "model": rights
        | {
            "digest": "a" * 64,
            "format": "safetensors",
            "permits_fine_tuning": True,
            "parameters": 10**9,
            "layers": 20,
            "hidden": 1600,
        },
        "training": dataset
        | {"digest": "b" * 64, "purposes": ["train"], "lineage": ["c" * 64]},
        "holdout": dataset
        | {"digest": "d" * 64, "purposes": ["evaluate"], "lineage": ["e" * 64]},
        "context": 1024,
        "microbatch": 1,
        "trainable_parameters": 10**6,
        "precision": "bf16",
        "retain_checkpoints": 2,
        "capacity": {
            "runtime_compatibility": "owner_verified",
            "vram_available_mib": 16000,
            "ram_available_mib": 32000,
            "disk_available_mib": 60000,
        },
    }


def evaluate(spec, attested=True):
    return preflight.inspect(preflight.Plan.model_validate(spec), attested=attested)


def test_lora_planning_only(spec):
    result = evaluate(spec)
    assert result["status"] == "PLAN_REVIEW_REQUIRED"
    assert result["execution_supported"] is False
    assert result["execution_authorized"] is False
    assert result["estimate"]["weights_mib"] == 1908
    assert result["estimate"]["optimizer_mib"] == 12
    assert result["estimate"]["activation_proxy_mib"] == 63
    assert result["estimate"]["planning_budget_mib"]["vram"] == 2480
    assert result["estimate"]["measured"] is False
    assert result["estimate"]["peak_memory_mib"] is None
    assert evaluate(spec, attested=False)["blockers"] == ["rights_attestation_missing"]


def test_reject_unlicensed_or_shared_holdout(spec):
    spec["model"]["license"] = "NOASSERTION"
    spec["training"]["expires"] = 1
    spec["holdout"].update(lineage=["c" * 64], purposes=["evaluate", "train"])
    result = evaluate(spec)
    assert result["status"] == "BLOCKED"
    assert set(result["blockers"]) == {
        "model_rights_unverified",
        "training_rights_unverified",
        "holdout_rights_unverified",
        "overlapping_lineage",
    }


def test_qlora_capacity_requires_compatible_runtime(spec):
    spec["method"] = "qlora"
    spec["capacity"].update(vram_available_mib=1, runtime_compatibility="incompatible")
    result = evaluate(spec)
    assert set(result["blockers"]) == {
        "vram_budget_unverified",
        "runtime_unverified",
        "quantization_runtime_unverified",
    }
    assert result["estimate"]["weights_mib"] == 479


def test_preference_and_distillation_limits(spec):
    spec["method"] = "dpo"
    assert evaluate(spec)["blockers"] == [
        "incompatible_training_format",
        "incompatible_holdout_format",
    ]
    spec["training"]["format"] = spec["holdout"]["format"] = "preference_pairs"
    assert evaluate(spec)["status"] == "PLAN_REVIEW_REQUIRED"
    spec["method"] = "distillation"
    spec["training"].update(format="teacher_targets", source="local_teacher")
    spec["holdout"]["format"] = "supervised_pairs"
    assert evaluate(spec)["blockers"] == ["teacher_rights_or_lineage_unverified"]
    spec["teacher"] = {
        k: spec["model"][k]
        for k in ("owner", "license", "expires", "consent", "local_only")
    } | {
        "digest": "c" * 64,
        "source": "local",
        "targets": "offline_response",
        "permits_distillation": True,
    }
    assert evaluate(spec)["status"] == "PLAN_REVIEW_REQUIRED"


def test_cli_refuses_link_duplicate_and_unknown_fields(tmp_path, capsys, spec):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(spec))
    assert preflight.main([str(plan), "--attest-independent-rights"]) == 0
    assert json.loads(capsys.readouterr().out)["execution_authorized"] is False
    link = tmp_path / "alias.json"
    link.symlink_to(plan)
    with pytest.raises(SystemExit) as exc:
        preflight.main([str(link), "--attest-independent-rights"])
    assert exc.value.code == 2

    for raw in (
        '{"schema_version": 1, "schema_version": 1}',
        json.dumps(spec | {"command": []}),
    ):
        plan.write_text(raw)
        with pytest.raises(SystemExit) as exc:
            preflight.main([str(plan)])
        assert exc.value.code == 2
    assert "command" not in capsys.readouterr().err

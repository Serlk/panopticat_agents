"""Private handoff under disposable keys. No real service, signer or skill changes."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from worker import lab_artifacts, lab_backup, lab_release
from worker import lab_registry as reg
from worker import skill_review as review

from .test_file_view import commit
from .test_profiles import add, put
from .test_rag_reports import client
from .test_skill_followup import baseline, observe, setup
from .test_skill_shadow import candidate, origin
from .test_skill_trial import HISTORY, PATH, request
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

NEW = "traction friction сцепление"


def authority(e):
    folder = e.root.parent / "trust"
    folder.mkdir(mode=0o700)
    key = Ed25519PrivateKey.generate()
    pub = folder / (reg.scope(e, "demo") + ".pub")
    pub.write_bytes(key.public_key().public_bytes_raw())
    return pub, key


def sign(key, raw, decision="ENDORSED"):
    return raw, decision, key.sign(review.challenge(raw, decision))


@host
@run
async def test_exact_owner_handoff_private_signature_and_restore(e):
    paths = setup(e)
    before = paths["physics"].read_bytes()
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            source, done = await baseline(e, c)
            assert (await observe(c, done))["review"] == "NOT_SUBMITTED"
            args = e, "demo", done["receipt"], NEW
            raw = review.handoff(*args)
            assert raw == review.handoff(*args)
            data = json.loads(raw)
            assert data["before"] == "read fixture" and data["after"] == NEW
            assert data["source"] == source["receipt"]
            assert data["candidate_sha256"] == reg.sha(
                before.replace(b"read fixture", NEW.encode())
            )
            assert b"Use units" not in raw and b"adhesion" not in raw
            assert (await observe(c, done))["review"] == "PENDING"
            for bad in (
                sign(Ed25519PrivateKey.generate(), raw),
                (raw, "ENDORSED", sign(key, raw, "DECLINED")[2]),
                sign(key, reg.encode(data | {"after": "different"})),
            ):
                with pytest.raises(ValueError):
                    review.handoff(*args, signed=bad)
            assert (await observe(c, done))["review"] == "PENDING"
            signed = sign(key, raw)
            for _ in range(2):
                review.handoff(*args, signed=signed)
            with pytest.raises(ValueError):
                review.handoff(*args, signed=sign(key, raw, "DECLINED"))
            assert (await observe(c, done))["review"] == "ENDORSED"
            assert paths["physics"].read_bytes() == before and not e.all()
            rows = e.db.execute(
                "SELECT status FROM lab_history WHERE kind='skill_review' ORDER BY seq"
            )
            assert [r[0] for r in rows] == ["PENDING", "ENDORSED"]
            assert lab_backup.verify(e) == 5
            dumped = (await c.post(PATH, json=HISTORY)).text + json.dumps(
                await observe(c, done)
            )
            for digest, body in e.db.execute("SELECT digest,body FROM lab_objects"):
                dumped += reg.read(e.root, data["scope"], digest).decode() + body
            assert not any(
                word in dumped
                for word in ("physics", "read fixture", "traction", "Use units")
            )
            assert any(
                r["event"] == "LAB_SKILL_REVIEW_ENDORSED"
                for r in lab_artifacts.timeline(e, "demo", 1e12, 50)
            )
            pub.write_bytes(
                Ed25519PrivateKey.generate().public_key().public_bytes_raw()
            )
            assert (await observe(c, done))["review"] == "UNVERIFIED"
            pub.write_bytes(key.public_key().public_bytes_raw())
            lab_backup.restrict_restored(e, e)
            await observe(c, done, 409)
            with pytest.raises(ValueError):
                review.handoff(*args, signed=signed)


@host
@run
async def test_wrong_project_key_catalog_method_and_revision(e):
    paths = setup(e)
    pub, key = authority(e)
    async with client(e) as c:
        _, done = await baseline(e, c)
        args = e, "demo", done["receipt"]
        with (
            patch.object(lab_release, "PUBLIC", pub.parent),
            patch.object(review, "PUBLIC", pub.parent / "missing"),
            pytest.raises(OSError),
        ):
            review.handoff(*args, NEW)
        with patch.object(review, "PUBLIC", pub.parent):
            for text in [NEW + "x", NEW + " ", NEW + "\nother"]:
                with pytest.raises(ValueError):
                    review.handoff(*args, text)
            with (
                patch.object(review.rag_trial, "methodology", return_value="f" * 64),
                pytest.raises(ValueError),
            ):
                review.handoff(*args, NEW)
            assert (await observe(c, done))["review"] == "NOT_SUBMITTED"
            raw = review.handoff(*args, NEW)
            signed = sign(key, raw)
            e.daemon = True
            add(e, "second")
            roots = e.root / "profile-skills/projects"
            shutil.copytree(roots / "demo", roots / "second")
            put(
                e,
                pid="second",
                kind="godot_game",
                text='[skills]\nshared=["geometry","physics","verify"]',
            )
            with pytest.raises(ValueError):
                review.handoff(e, "second", done["receipt"], NEW, signed=signed)
            before = paths["physics"].read_bytes()
            paths["physics"].write_bytes(before.replace(b"read fixture", NEW.encode()))
            with pytest.raises(ValueError):
                review.handoff(*args, NEW, signed=signed)
            paths["physics"].write_bytes(before)
            (e.cwd / "new.txt").write_text("different head")
            commit(e.cwd)
            with pytest.raises(ValueError):
                review.handoff(*args, NEW, signed=signed)
            assert (await observe(c, done))["review"] == "UNVERIFIED"


@host
@run
async def test_denial_and_tamper_fail_closed(e):
    setup(e)
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            _, done = await baseline(e, c)
            args = e, "demo", done["receipt"], NEW
            raw = review.handoff(*args)
            review.handoff(*args, signed=sign(key, raw, "DECLINED"))
            assert (await observe(c, done))["review"] == "DECLINED"
            for action in ("prepare", "record", "approve"):
                assert (
                    await c.post(
                        PATH, json={"action": action, "receipt": done["receipt"]}
                    )
                ).status_code == 409
            e.db.execute(
                "UPDATE lab_objects SET body=json_set(body,'$.signature',?) WHERE kind='skill_review'",
                ("aa" * 64,),
            )
            assert (await observe(c, done))["review"] == "UNVERIFIED"
            e.db.execute("DELETE FROM lab_history WHERE kind='skill_review'")
            with pytest.raises(ValueError):
                review.handoff(*args)


@host
@run
async def test_inconclusive_and_export_scope(e):
    setup(e)
    pub, _ = authority(e)
    with (
        patch.object(review, "PUBLIC", pub.parent),
        tempfile.TemporaryDirectory(dir="/tmp") as outside,
    ):
        async with client(e) as c:
            source = await origin(e, c)
            s = candidate(e, source, "traction")
            done = await request(c, s, await request(c, s))
            assert done["metrics"]["finding"]["status"] == "INCONCLUSIVE"
            with pytest.raises(ValueError):
                review.handoff(e, "demo", done["receipt"], "traction")
            folder = Path(outside) / "packets"
            folder.mkdir(mode=0o700)
            other = folder.parent / "link"
            other.symlink_to(folder)
            inside = e.cwd / "sub"
            inside.mkdir(mode=0o700)
            for destination in (other, e.root, inside):
                with pytest.raises(ValueError):
                    review.export(e, destination, b"fixture")
            other_repo = folder.parent / "unregistered"
            (other_repo / ".git").mkdir(parents=True)
            unregistered = other_repo / "packets"
            unregistered.mkdir(mode=0o700)
            with pytest.raises(ValueError):
                review.export(e, unregistered, b"fixture")
            with (
                patch.object(review.os, "fsync", side_effect=OSError),
                pytest.raises(OSError),
            ):
                review.export(e, folder, b"fixture")
            assert not list(folder.iterdir())
            out = folder / review.export(e, folder, b"fixture")
            assert out.stat().st_mode & 0o777 == 0o600
            assert review.export(e, folder, b"fixture") == out.name
            out.write_bytes(b"other")
            with pytest.raises(ValueError):
                review.export(e, folder, b"fixture")
            assert out.read_bytes() == b"other"


@host
@run
async def test_cli_with_existing_store_and_offline_message(e):
    setup(e)
    src = Path(review.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir="/tmp") as outside:
        home = Path(outside)
        config = home / ".config/kimi-worker"
        trust = config / "skill-reviewers"
        trust.mkdir(mode=0o700, parents=True)
        settings = (src / "config.example.toml").read_text()
        settings = settings.replace(
            '"~/.local/state/kimi-worker"', json.dumps(str(e.root))
        )
        settings = settings.replace(
            '"~/.local/share/kimi-worker-demo"', json.dumps(str(e.cwd))
        )
        (config / "config.toml").write_text(settings)
        key = Ed25519PrivateKey.generate()

        def cli(*args, body=b"", offline=False):
            return subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(src / "entry.py"),
                    "skill-review",
                    *args,
                ],
                cwd=e.cwd,
                env={
                    "HOME": str(home / "reviewer" if offline else home),
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C.UTF-8",
                },
                input=body,
                capture_output=True,
                check=True,
                timeout=15,
            ).stdout

        scope = cli("scope", "demo").decode().strip()
        assert scope == reg.scope(e, "demo")
        (trust / (scope + ".pub")).write_bytes(key.public_key().public_bytes_raw())
        with patch.object(review, "PUBLIC", trust):
            async with client(e) as c:
                _, done = await baseline(e, c)
                name = cli(
                    "prepare",
                    "demo",
                    done["receipt"],
                    str(home),
                    body=(NEW + "\n").encode(),
                )
                packet = home / name.decode().strip()
                assert packet.name == reg.sha(packet.read_bytes()) + ".json"
                assert (await observe(c, done))["review"] == "PENDING"
                msg = cli("message", "ENDORSED", str(packet), offline=True)
                signature = home / "decision.sig"
                signature.write_bytes(key.sign(msg))
                assert (
                    cli("record", "demo", str(signature), "ENDORSED", str(packet))
                    == b"ENDORSED\n"
                )
                assert (await observe(c, done))["review"] == "ENDORSED"


@host
@run
async def test_restored_copy_cannot_inherit_signed_decision(e):
    from worker.engine import Engine

    setup(e)
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            _, done = await baseline(e, c)
            receipt = done["receipt"]
            raw = review.handoff(e, "demo", receipt, NEW)
            signed = sign(key, raw)
            review.handoff(e, "demo", receipt, NEW, signed=signed)
            restored = Engine(
                e.cfg.model_copy(
                    update={"workspace_root": str(e.root.parent / "restored")}
                ),
                e.cwd,
            )
            try:
                e.db.backup(restored.db)
                assert lab_backup.verify(e, restored.root) == 5
                assert lab_backup.verify(restored) == 5
                assert not (restored.root / "profile-skills").exists()
                lab_backup.restrict_restored(e, restored)
                ns = reg.scope(restored, "demo")
                assert (
                    reg.fetch(restored, ns, review.KIND, receipt, 1)["status"]
                    == "HISTORICAL"
                )
                shutil.copytree(
                    e.root / "profile-skills", restored.root / "profile-skills"
                )
                with pytest.raises(ValueError):
                    review.handoff(restored, "demo", receipt, NEW, signed=signed)
                assert (await observe(c, done))["review"] == "ENDORSED"
            finally:
                restored.db.close()

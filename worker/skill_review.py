"""Private, independent review of one tested description. No catalog writes."""

import argparse
import json
import os
import secrets
import stat
import sys
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import (
    atlas,
    lab_release,
    memory,
    rag_trial,
    registry,
    skill_followup,
    skill_shadow,
)
from . import lab_registry as reg
from . import skill_trial as trial
from .policy import CONFIG, load, require

PUBLIC = CONFIG.parent / "skill-reviewers"
KIND = "skill_review"
ACTION = "panopticat-skill-description-review-only-v1"
DECISIONS = ("ENDORSED", "DECLINED")
LIMIT = 16384


def state(e, match):
    row = e.db.execute(
        "SELECT digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=1",
        (match.ns, KIND, match.receipt),
    ).fetchone()
    history = [
        tuple(r)
        for r in e.db.execute(
            "SELECT status,digest FROM lab_history WHERE scope=? AND kind=? AND id=? AND version=1 ORDER BY seq LIMIT 3",
            (match.ns, KIND, match.receipt),
        )
    ]
    if not row:
        require(not history, "incomplete review")
        return None
    obj = json.loads(row[1], object_pairs_hook=reg.unique)
    status = obj["status"]
    expected = [("PENDING", row[0])]
    if status in DECISIONS:
        expected.append((status, row[0]))
    require(
        history == expected
        and status == expected[-1][0]
        and obj["id"] == match.receipt
        and obj["version"] == 1
        and obj["digest"] == row[0]
        and (("signature" in obj) == (status in DECISIONS)),
        "invalid review history",
    )
    return obj


def eligibility(match, method, plan, metrics):
    require(
        metrics["finding"]["status"] == "REVIEW_CANDIDATE"
        and plan["methodology"] == method
        and match.current == "lexical",
        "fresh comparison on the original required",
    )


def packet(e, pid, evidence, desc):
    """Derive the packet and the candidate from the same authorized bytes."""
    match, plan, metrics = evidence.match, evidence.plan, evidence.metrics
    name = match.name
    raw, old = evidence.raw, evidence.entry
    shadow = plan["shadow"]
    item = skill_shadow.Candidate(source=shadow["source"], name=name, description=desc)
    content = skill_shadow.render(raw, old, name, desc)
    digest = reg.sha(content)
    tag = skill_followup.version_tagger(e, match.ns, match.agent, match.category)
    require(
        memory.safe(old.description)
        and memory.safe(name)
        and trial.token(e, match.ns, "description", item.model_dump())
        == shadow["version"]
        and tag(name, old.digest) == match.original
        and tag(name, digest) == match.candidate
        and len(content) - old.size == shadow["skill_bytes_delta"],
        "trial bytes changed",
    )
    return {
        "action": ACTION,
        "project": pid,
        "scope": match.ns,
        "receipt": match.receipt,
        "report": match.report,
        "source": shadow["source"],
        "source_report": shadow["report"],
        "policy": plan["policy"],
        "methodology": plan["methodology"],
        "revision": match.revision,
        "profile_version": match.profile_version,
        "agent": match.agent,
        "category": match.category,
        "skill": name,
        "skill_scope": old.scope,
        "before": old.description,
        "after": desc,
        "original_sha256": old.digest,
        "candidate_sha256": digest,
        "reason": evidence.proposal,
        "finding": metrics["finding"],
        "paired": metrics["arms"]["description"]["paired"],
        "cases": plan["cases"],
        "controls": plan["controls"],
        "target": {arm: metrics["arms"][arm]["target"] for arm in skill_followup.ARMS},
    }, content


def envelope(fields, reviewer, nonce, packet_hash):
    return {
        "action": ACTION,
        "scope": fields["scope"],
        "receipt": fields["receipt"],
        "report": fields["report"],
        "policy": fields["policy"],
        "reviewer": reviewer,
        "nonce": nonce,
        "packet_sha256": packet_hash,
    }


def message(binding, decision):
    require(decision in DECISIONS, "unsupported decision")
    return reg.encode(
        {
            "action": ACTION,
            "decision": decision,
            "binding": reg.sha(reg.encode(binding)),
        }
    )


def challenge(raw, decision):
    """Offline reviewer operation. Never loads the service or a signing key."""
    data = json.loads(raw, object_pairs_hook=reg.unique)
    require(
        len(raw) <= LIMIT and raw == reg.encode(data) and data["action"] == ACTION,
        "noncanonical skill packet",
    )
    return message(
        envelope(data, data["reviewer"], data["nonce"], reg.sha(raw)), decision
    )


def verify(key, binding, decision, signature):
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(
            signature, message(binding, decision)
        )
    except InvalidSignature:
        raise ValueError("invalid review") from None


def checked(e, match, obj, plan, key):
    private = reg.read(e.root, match.ns, obj["digest"])
    data = json.loads(private, object_pairs_hook=reg.unique)
    expected = envelope(
        {
            "scope": match.ns,
            "receipt": match.receipt,
            "report": match.report,
            "policy": plan["policy"],
        },
        reg.sha(key),
        data["nonce"],
        data["packet_sha256"],
    )
    require(
        private == reg.encode(expected) and obj["policy"] == plan["policy"],
        "changed binding",
    )
    if obj["status"] in DECISIONS:
        verify(key, expected, obj["status"], bytes.fromhex(obj["signature"]))
    return expected


def handoff(e, pid, receipt, desc, *, signed=None):
    """Prepare or reconstitute a packet. Only a detached decision can close it."""
    method = rag_trial.methodology()
    e.assert_current()
    evidence = skill_followup.evidence(e, pid, receipt)
    pin, match, plan = evidence.grant, evidence.match, evidence.plan
    eligibility(match, method, plan, evidence.metrics)
    key = lab_release.review_key(PUBLIC, match.ns)
    git = memory.scope(e, pid, False)[2]
    require(memory.head(git) == match.revision, "revision moved")
    fields, _ = packet(e, pid, evidence, desc)
    with e.transaction():
        obj = state(e, match)
        nonce = (
            checked(e, match, obj, plan, key)["nonce"] if obj else secrets.token_hex(16)
        )
        raw = reg.encode(fields | {"nonce": nonce, "reviewer": reg.sha(key)})
        require(len(raw) <= LIMIT, "packet too large")
        binding = envelope(fields, reg.sha(key), nonce, reg.sha(raw))
        if not obj:
            require(not signed, "no pending review")
            obj = {
                "id": receipt,
                "version": 1,
                "policy": plan["policy"],
                "status": "PENDING",
                "digest": reg.put(e.root, match.ns, reg.encode(binding)),
            }
            reg.register(e, pid, match.ns, KIND, obj)
        require(obj["digest"] == reg.sha(reg.encode(binding)), "wrong packet")
        if signed:
            submitted, decision, signature = signed
            require(submitted == raw, "packet changed")
            verify(key, binding, decision, signature)
            updated = obj | {"status": decision, "signature": signature.hex()}
            if updated != obj:
                require(obj["status"] == "PENDING", "decision already recorded")
                require(
                    e.db.execute(
                        "UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=1 AND body=?",
                        (
                            reg.encode(updated).decode(),
                            match.ns,
                            KIND,
                            receipt,
                            reg.encode(obj).decode(),
                        ),
                    ).rowcount
                    == 1,
                    "review changed",
                )
                reg.event(e, pid, match.ns, KIND, updated)
        else:
            require(obj["status"] == "PENDING", "decision already recorded")
        require(
            skill_followup.resolve(e, pid, receipt) == (pin, match)
            and lab_release.review_key(PUBLIC, match.ns) == key
            and memory.head(git) == match.revision,
            "source changed",
        )
        e.assert_current()
    return raw


async def projection(e, pid, match):
    """Called only inside the authorized, revalidated follow-up read."""
    try:
        obj = state(e, match)
        if not obj:
            return "NOT_SUBMITTED"
        git = memory.scope(e, pid, False)[2]
        method = await memory.bounded_read(rag_trial.methodology)
        require(
            await memory.bounded_read(memory.head, git) == match.revision,
            "different HEAD",
        )
        plan, _, result = skill_shadow.recorded(e, match.ns, match.receipt)
        eligibility(match, method, plan, result["metrics"])
        require(obj == state(e, match), "review changed")
        checked(e, match, obj, plan, lab_release.review_key(PUBLIC, match.ns))
        return obj["status"]
    except atlas.ERRORS + (RecursionError,):
        return "UNVERIFIED"


def private_directory(e, directory):
    """CLI only. Never overwrite an existing file or place it inside a project."""
    directory = Path(directory).absolute()
    info = directory.stat()
    require(
        directory.resolve(strict=True) == directory
        and stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & 0o077
        and not directory.is_relative_to(e.root)
        and registry.boundary(e, directory) is None
        and not directory.is_relative_to(CONFIG.parent)
        and not directory.is_relative_to(PUBLIC),
        "private non-project directory required",
    )
    return directory, info


def export(e, directory, raw):
    directory, info = private_directory(e, directory)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        require(os.path.samestat(info, os.fstat(fd)), "changed directory")
        name = reg.sha(raw) + ".json"
        tmp = ".skill-" + secrets.token_hex(16)
        out = os.open(
            tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        try:
            with os.fdopen(out, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            require(
                os.path.samestat(info, private_directory(e, directory)[1]),
                "changed directory",
            )
            try:
                os.link(tmp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            except FileExistsError:
                # A crash can occur after publication but before CLI acknowledgement.
                src = os.open(
                    name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
                )
                with os.fdopen(src, "rb") as stream:
                    st = os.fstat(src)
                    require(
                        stat.S_ISREG(st.st_mode)
                        and st.st_uid == os.getuid()
                        and st.st_nlink == 1
                        and not st.st_mode & 0o077
                        and stream.read(LIMIT + 1) == raw,
                        "conflicting packet",
                    )
        finally:
            os.unlink(tmp, dir_fd=fd)
        os.fsync(fd)
        return name
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(
        description="Independent review and owner control of a scoped skill description"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("scope").add_argument("project")
    from typing import get_args

    from . import profiles, skill_release

    for action in ("activate", "rollback", "status"):
        cmd = actions.add_parser(action)
        cmd.add_argument("project")
        if action == "activate":
            cmd.add_argument("packet")
        else:
            cmd.add_argument("agent", choices=get_args(profiles.Agent))
            cmd.add_argument("category", choices=get_args(profiles.Category))
    prep = actions.add_parser("prepare")
    prep.add_argument("project")
    prep.add_argument("receipt")
    prep.add_argument("directory")
    for action in ("message", "record"):
        sub = actions.add_parser(action)
        if action == "record":
            sub.add_argument("project")
            sub.add_argument("signature")
        sub.add_argument("decision", choices=DECISIONS)
        sub.add_argument("packet")
    args = parser.parse_args()
    try:
        if args.action in ("message", "record"):
            raw = reg.regular(args.packet, LIMIT)
            msg = challenge(raw, args.decision)
            if args.action == "message":
                sys.stdout.buffer.write(msg)
                return
        from .engine import Engine

        e = Engine(load(), existing=True)
        e.live_memory_config = True
        try:
            if args.action == "scope":
                e.project(args.project)
                print(reg.scope(e, args.project))
            elif args.action == "status":
                e.project(args.project)
                print(
                    json.dumps(
                        skill_release.status(e, args.project, args.agent, args.category)
                    )
                )
            elif args.action in ("activate", "rollback"):
                require(sys.stdin.isatty(), "owner terminal required")
                if args.action == "activate":
                    packet_data = reg.regular(args.packet, LIMIT)
                    confirmation = input(
                        "Confirm SHA-256 of reviewed packet for activation: "
                    )
                    obj = skill_release.activate(
                        e, args.project, packet_data, confirmation
                    )
                else:
                    confirmation = input("Confirm release digest for rollback: ")
                    obj = skill_release.rollback(
                        e, args.project, args.agent, args.category, confirmation
                    )
                print(json.dumps({k: obj[k] for k in ("status", "version", "digest")}))
            elif args.action == "prepare":
                private_directory(e, args.directory)
                desc = sys.stdin.buffer.read(1025)
                require(len(desc) <= 1024, "bounded description")
                data = handoff(
                    e, args.project, args.receipt, desc.decode().removesuffix("\n")
                )
                print(export(e, args.directory, data))
            else:
                obj = json.loads(raw)
                handoff(
                    e,
                    args.project,
                    obj["receipt"],
                    obj["after"],
                    signed=(raw, args.decision, reg.regular(args.signature, 64)),
                )
                print(args.decision)
        finally:
            e.db.close()
    except atlas.ERRORS + (RecursionError, EOFError):
        parser.error("skill review unavailable or evidence changed")


if __name__ == "__main__":
    main()

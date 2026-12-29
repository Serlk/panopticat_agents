"""A single project description in memory. No skill writes, dispatch or learning."""

from dataclasses import replace

from pydantic import Field

from . import context, memory, profiles, semantic
from . import lab_registry as reg
from .policy import Strict, require

METHOD = "skill-description-v1"


class Candidate(Strict):
    source: reg.Digest
    name: profiles.Name
    description: str = Field(min_length=1, max_length=210)


def proposal(arms):
    """Count cases, not labels. A signal suggests a hypothesis, never a culprit."""
    base = arms["lexical"]
    gaps = base.get("no_terms", 0)
    controls = base["false_controls"]
    if gaps < 2 and controls < 2:
        return None
    return {
        "protocol": METHOD,
        "status": "PROPOSED",
        "no_terms": gaps,
        "false_controls": controls,
    }


def recorded(e, ns, receipt):
    from . import skill_trial as trial

    rows = e.db.execute(
        "SELECT id FROM lab_objects WHERE scope=? AND kind=? AND version=1 AND digest=? LIMIT 2",
        (ns, trial.KIND, receipt),
    ).fetchall()
    require(len(rows) == 1, "one local source required")
    key = rows[0][0]
    plan, obj = trial.load(e, ns, key)
    require(
        plan
        and obj["status"] == "RECORDED"
        and obj["digest"] == receipt
        and not trial.exposed(e, ns, key),
        "missing recorded trial",
    )
    result = trial.public(e, plan, obj)
    require(
        reg.fetch(e, ns, trial.REPORT, key, 1)["status"] == "OBSERVED",
        "archived report",
    )
    return plan, obj, result


def evidence(e, ns, sample, method, policy, catalog):
    receipt = sample.candidate.source
    plan, obj, result = recorded(e, ns, receipt)
    require(
        not sample.npu
        and not plan.get("shadow")
        and plan["methodology"] == method
        and plan["policy"] == policy
        and plan["catalog"] == catalog
        and plan["revision"] == sample.revision
        and plan["agent"] == sample.agent
        and plan["category"] == sample.category
        and plan["k"] == sample.k,
        "source not applicable",
    )
    require(
        result["metrics"].get("proposal") == proposal(result["metrics"]["arms"])
        and result["metrics"].get("proposal"),
        "verified observation required",
    )
    return {"source": receipt, "report": obj["result"], "protocol": METHOD}


def project_source(e, pid, sample, index, fixed):
    c = sample.candidate
    name = c.name
    require(
        index.available(name, sample.agent) and name not in fixed.hashes,
        "optional local skill required",
    )
    return local_file(e, pid, name, index.entries[name])


def local_file(e, pid, name, old):
    profile = profiles.stored(e, pid)[1]
    path, raw, description = context._document(e, profile, old.scope, name)
    require(
        path
        == e.root / "profile-skills" / "projects" / pid / old.scope / name / "SKILL.md"
        and reg.sha(raw) == old.digest
        and description == old.description,
        "project skill changed",
    )
    return raw, old


def render(raw, old, name, desc):
    """Use exactly the same bytes in the holdout and independent handoff."""
    description = old.description
    require(
        memory.safe(desc)
        and desc == " ".join(desc.split())
        and len(name) + 1 + len(desc) <= 220,
        "invalid description",
    )
    replacement = raw.replace(
        b"\ndescription: " + description.encode() + b"\n",
        b"\ndescription: " + desc.encode() + b"\n",
        1,
    )
    require(
        len(replacement) <= 16384
        and context.skill_description(replacement, old.scope, name) == desc,
        "invalid metadata",
    )
    return replacement


def replace_description(raw, old, name, desc):
    replacement = render(raw, old, name, desc)
    return replace(
        old, description=desc, digest=reg.sha(replacement), size=len(replacement)
    )


def simulate(e, pid, sample, index, fixed, cases):
    """Keep the original targets even if the new byte cost makes them infeasible."""
    raw, old = project_source(e, pid, sample, index, fixed)
    name, desc = sample.candidate.name, sample.candidate.description
    candidate = replace_description(raw, old, name, desc)
    preview = replace(index, entries=index.entries | {name: candidate})
    original = cases[0].catalog.rows
    row = next((r for r in original if r["skill"] == name), None)
    text = name + " " + desc
    require(row and row["text"] != text and memory.safe(text), "unchanged projection")
    lexicon = semantic.Lexicon(
        [r | {"text": text} if r["skill"] == name else r for r in original]
    )
    require(len(lexicon.rows) == len(original), "candidate omitted")
    changed = []
    for case in cases:
        rows, lexical = lexicon.shortlist(case.request.query)
        changed.append(case._replace(rows=rows, lexical=lexical, catalog=lexicon))
    return changed, preview, candidate.size - old.size


def decision(arms):
    baseline, candidate = arms["lexical"], arms["description"]
    pair = candidate["paired"]
    require(
        candidate["mandatory_retained"] == baseline["mandatory_retained"],
        "required set changed",
    )
    regression = (
        pair["losses"]
        or candidate["false_controls"] > baseline["false_controls"]
        or candidate["irrelevant"] > baseline["irrelevant"]
        or candidate["correct"] < baseline["correct"]
    )
    return {
        "status": "REGRESSION"
        if regression
        else "REVIEW_CANDIDATE"
        if pair["gains"] >= 2
        else "INCONCLUSIVE",
        "bytes_delta": candidate["proposed_bytes"] - baseline["proposed_bytes"],
    }

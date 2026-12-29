"""One private, prospective comparison over an owner-supplied skill holdout."""

import json
import math
import time
from collections import deque
from collections.abc import Callable
from typing import Literal, NamedTuple

from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    atlas,
    context,
    embedding_profiles,
    lab_metrics,
    lab_trials,
    local_order,
    memory,
    profiles,
    rag_compare,
    rag_reports,
    rag_trial,
    routing,
    semantic,
    skill_shadow,
)
from . import lab_registry as reg
from .policy import Strict, require

KIND = "skill_trial"
REPORT = "skill_report"
PROTOCOL = "skill-selection-v1"
LIMIT = 32768


class Case(Strict):
    query: str = Field(min_length=1, max_length=240)
    family: reg.ID
    expected: list[profiles.Name] = Field(max_length=8)


class Sample(Strict):
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    category: profiles.Category
    agent: profiles.Agent
    k: int = Field(ge=1, le=8)
    npu: bool
    candidate: skill_shadow.Candidate | None = None
    cases: list[Case] = Field(min_length=4, max_length=20)
    independent: bool
    rights_verified: bool
    consent: bool


class Operation(Strict):
    action: Literal["register", "run", "history", "evidence"]
    sample: Sample | None = None
    receipt: reg.Digest | None = None


def tagger(e, ns, purpose):
    """Reuse the local salt only for the lifetime of a single read snapshot."""
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    return lambda value: rag_trial.tag(salt, ns, PROTOCOL + "/" + purpose, value)


def token(e, ns, purpose, value):
    return tagger(e, ns, purpose)(value)


def observe(e, pid, query):
    """Ordinary suggestions remain available, but exposed holdouts cannot be run."""
    try:
        ns = reg.scope(e, pid)
    except (ValueError, OSError):
        # Lab trials require a registered, plain Git root.
        return
    tag = token(e, ns, "query", rag_trial.normalize(query))
    if not hasattr(e, "skill_explored"):
        e.skill_explored = deque(maxlen=1024)
    e.skill_explored.append(tag)
    mark_reserved(e, ns, tag)
    return ns, tag


def mark_reserved(e, ns, tag):
    # Only an owner-reserved cohort can leave a durable marker. No text,
    # skill name, exploratory hash or new observation for unrelated queries.
    row = e.db.execute(
        """SELECT h.trial FROM lab_holdouts h JOIN lab_objects o
        ON o.scope=h.scope AND o.id=h.trial AND o.kind=? AND o.version=1
        WHERE h.scope=? AND h.tag=? AND json_extract(o.body,'$.status') IN ('READY','STARTED')""",
        (KIND, ns, tag),
    ).fetchone()
    if row:
        e.db.execute(
            "INSERT OR IGNORE INTO lab_holdouts VALUES(?,?,?)",
            (ns, "skill-exposure:" + row[0], "exposed"),
        )


def exposed(e, ns, key):
    return (
        e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=?",
            (ns, "skill-exposure:" + key),
        ).fetchone()
        is not None
    )


def contract(e, ns, sample):
    # Leave space for the receipt in the same authenticated 8 KiB request.
    require(
        len(
            json.dumps(
                {
                    "action": "run",
                    "sample": sample.model_dump(exclude_none=True),
                    "receipt": "0" * 64,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        )
        <= 8192,
        "sample too large",
    )

    require(
        sample.independent and sample.consent and sample.rights_verified,
        "owner evaluation only",
    )
    queries = sorted(rag_trial.normalize(q.query) for q in sample.cases)
    families = sorted(q.family.casefold() for q in sample.cases)
    require(
        all(queries)
        and all(memory.safe(q.query) and memory.safe(q.family) for q in sample.cases)
        and len(set(queries)) == len(set(families)) == len(queries),
        "repeated or unsafe input",
    )
    controls = sum(not q.expected for q in sample.cases)
    require(2 <= controls <= len(queries) - 2, "need controls and positives")
    tags = sorted(
        token(e, ns, kind, x)
        for kind, values in (("query", queries), ("family", families))
        for x in values
    )
    return {
        "id": token(e, ns, "cohort", queries),
        "inputs": token(e, ns, "labels", sample.model_dump(exclude_none=True)),
        "holdouts": tags,
        "cases": len(queries),
        "controls": controls,
    }


def selection(p, index, category, agent):
    rule = routing.rule_for(p, category)
    require(
        agent in rule.allowed_agents and (agent != "kimi" or p.kimi_enabled),
        "agent scope",
    )
    fixed = index.bundle(category, rule.required_skills, agent)
    require(not fixed.blocked and not fixed.missing, "policy unavailable")
    visible = [
        (name, entry.scope, entry.digest)
        for name, entry in index.entries.items()
        if index.available(name, agent)
    ]
    choice = embedding_profiles.resolve(p, "skills")
    stamp = reg.sha(
        reg.encode(
            [visible, p.model_dump(), rule.model_dump(), fixed.hashes, choice.summary()]
        )
    )
    return fixed, stamp, choice.id


def snapshot(e, pid, sample):
    pin, p, _, _ = memory.scope(e, pid, False)
    require(
        sample.agent in routing.rule_for(p, sample.category).allowed_agents
        and (sample.agent != "kimi" or p.kimi_enabled),
        "agent scope",
    )
    index = context.catalog(e, p)
    return pin, index, *selection(p, index, sample.category, sample.agent)


async def mark_obsolete(e, pid, items, method):
    proposals = [
        item
        for item in items
        if item["status"] == "RECORDED" and item["metrics"].get("proposal")
    ]
    if not proposals:
        return
    try:
        _, p, git, _ = memory.scope(e, pid, False)
        revision = await memory.bounded_read(memory.head, git)
        index = context.catalog(e, p)
    except atlas.ERRORS:
        for item in proposals:
            item["stale_source"] = True
        return
    for item in proposals:
        try:
            stamp = selection(p, index, item["category"], item["agent"])[1]
            if (item["methodology"], item["revision"], item["catalog"]) != (
                method,
                revision,
                stamp,
            ):
                item["stale_source"] = True
        except atlas.ERRORS:
            item["stale_source"] = True


class PreparedCase(NamedTuple):
    request: semantic.Inspect
    rows: list[dict]
    lexical: Callable[[dict], float]
    labels: set[str]
    wanted: set[str]
    catalog: semantic.Lexicon


def cases_for(e, pid, sample, index, fixed):
    p = profiles.stored(e, pid)[1]
    rows = [
        r
        for r in memory.skill_observations(e, p, False, index=index)
        if r["scope"] in ("shared", sample.agent)
    ]
    # Large scopes keep the previous comparison. Never call a truncated
    # list a full catalog. Count the same safe rows used in the actual ranker.
    catalog = semantic.Lexicon(rows)
    if len(catalog.rows) <= semantic.FULL_CATALOG_LIMIT:
        catalog.prepare_full()
    cases = []
    for case in sample.cases:
        expected = set(case.expected)
        target = index.bundle(sample.category, [*fixed.hashes, *expected], sample.agent)
        require(
            len(expected) == len(case.expected)
            and expected.isdisjoint(fixed.hashes)
            and not target.missing
            and not target.blocked,
            "invalid optional labels",
        )
        req = semantic.Inspect(
            action="skills",
            agent=sample.agent,
            category=sample.category,
            query=case.query.strip(),
            limit=sample.k,
        )
        ordered, lexical = catalog.shortlist(req.query)
        cases.append(
            PreparedCase(
                req,
                ordered,
                lexical,
                expected,
                set(target.hashes) - fixed.hashes.keys(),
                catalog,
            )
        )
    return cases


def packet(cases):
    # No prompts, instructions or labels enter the encoder. No interactive cache.
    rows = dict.fromkeys(
        [("query", case.request.query) for case in cases]
        + [("document", r["text"]) for case in cases for r in case.rows[:24]]
    )
    require(len(rows) <= 32, "one encoder request per trial")
    return [{"task": k, "text": v} for k, v in rows]


def assess(cases, index, fixed, vectors, preview=None, target=None):
    outcomes = {}
    exact_sets = {}
    references = {
        "policy": None,
        "lexical": "policy",
    }
    if cases[0].catalog.frequency is not None:
        references.update(expanded="lexical", catalog="lexical")
    if vectors:
        references["hybrid"] = "lexical"
    if preview:
        references["description"] = "lexical"
    for mode, reference in references.items():
        current_cases, active = preview[:2] if mode == "description" else (cases, index)
        target_counts = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
        no_terms = 0
        hits = extras = targets = exact = 0
        false_controls = missed_pool = added = mandatory = 0
        ranks = []
        correct = []
        start = time.perf_counter_ns()
        for req, rows, lexical, labels, wanted, catalog in current_cases:
            pool = rows if mode in ("expanded", "catalog") else rows[:24]
            scores = {}
            if mode == "hybrid":
                q = vectors["query", req.query]
                scores = {
                    i: math.sumprod(q, vectors["document", r["text"]])
                    for i, r in enumerate(pool)
                }
            choices = []
            if mode != "policy":
                choices, _ = semantic.rank(
                    req,
                    pool,
                    lexical,
                    scores,
                    {},
                    fixed,
                    active,
                    catalog=catalog if mode == "catalog" else None,
                )
            roots = [x["name"] for x in choices]
            selected = active.bundle(req.category, [*fixed.hashes, *roots], req.agent)
            require(
                not selected.blocked
                and not selected.missing
                and fixed.hashes.items() <= selected.hashes.items()
                and selected.size
                == fixed.size + sum(x["added_bytes"] for x in choices),
                "mandatory regression",
            )
            proposed = selected.hashes.keys() - fixed.hashes.keys()
            if target and mode in ("lexical", "description"):
                present, expected = target in proposed, target in wanted
                target_counts[
                    ("t" if present == expected else "f") + ("p" if present else "n")
                ] += 1
            hits += len(proposed & wanted)
            targets += len(wanted)
            extras += len(proposed)
            added += selected.size - fixed.size
            mandatory += len(fixed.hashes)
            correct.append(proposed == wanted)
            exact += correct[-1]
            if labels:
                if mode == "lexical":
                    # Count each question once, including labels outside top 24.
                    missed = labels - proposed
                    no_terms += any(
                        r["skill"] in missed and lexical(r) == 0 for r in rows
                    )
                ranks.append(
                    lab_metrics.ranking_metrics(
                        dict.fromkeys(labels, 1), roots, req.limit
                    )
                )
                missed_pool += len(labels - {x["skill"] for x in pool})
            else:
                false_controls += bool(proposed)
        metrics = {
            "mandatory_retained": mandatory,
            "additional": extras,
            "expected": targets,
            "correct": hits,
            "irrelevant": extras - hits,
            "exact": exact,
            "exact_95": list(lab_metrics.wilson(exact, len(cases))),
            "false_controls": false_controls,
            "precision": hits / extras if extras else None,
            "recall": hits / targets,
            "missed_shortlist": missed_pool if mode != "policy" else None,
            "proposed_bytes": fixed.size * len(cases) + added,
            "additional_bytes": added,
            "positive_root_metrics": {
                k: sum(r[k] for r in ranks) / len(ranks) for k in ranks[0]
            },
            "scoring_ms": round((time.perf_counter_ns() - start) / 1e6, 3),
        }
        if target and mode in ("lexical", "description"):
            metrics["target"] = target_counts
        if mode == "lexical":
            metrics["no_terms"] = no_terms
        if reference:
            previous = exact_sets[reference]
            metrics["reference"] = reference
            gains = sum(a and not b for a, b in zip(correct, previous, strict=True))
            losses = sum(b and not a for a, b in zip(correct, previous, strict=True))
            metrics["paired"] = {
                "gains": gains,
                "losses": losses,
                "ties": len(cases) - gains - losses,
            }
        exact_sets[mode] = correct
        outcomes[mode] = metrics
    return outcomes


def load(e, ns, key):
    plan, obj = lab_trials.load(e, ns, key, KIND, PROTOCOL, LIMIT)
    audit = list(
        e.db.execute(
            "SELECT status,digest FROM lab_history WHERE scope=? AND kind=? AND id=? ORDER BY seq LIMIT 4",
            (ns, KIND, key),
        )
    )
    if not plan:
        require(not audit, "lost plan")
        return None, None
    state = obj["status"]
    historical = state == "HISTORICAL"
    status = audit[-1][0] if historical and audit else state
    expected = (
        ["READY"]
        + (["STARTED"] if status != "READY" else [])
        + ([status] if status in ("INTERRUPTED", "RECORDED") else [])
    )
    require(
        status == expected[-1]
        and [tuple(x) for x in audit] == [(s, obj["digest"]) for s in expected]
        and plan["policy"] == obj["policy"]
        and ("result" in obj) == (status == "RECORDED")
        and [
            r[0]
            for r in e.db.execute(
                "SELECT tag FROM lab_holdouts WHERE scope=? AND trial=? ORDER BY tag LIMIT 41",
                (ns, key),
            )
        ]
        == plan["holdouts"],
        "invalid skill receipt",
    )
    return plan, obj


def public(e, plan, obj):
    data = {
        name: plan[name]
        for name in (
            "cases",
            "controls",
            "category",
            "agent",
            "revision",
            "npu",
            "k",
            "profile",
            "space",
            "catalog",
            "methodology",
            "created",
        )
    }
    data.update(status=obj["status"], receipt=obj["digest"])
    if plan.get("shadow"):
        data["shadow"] = plan["shadow"]
        if plan.get("observations") and obj["status"] == "RECORDED":
            data["can_compare"] = True
    if obj["status"] == "READY" and exposed(e, plan["scope"], plan["id"]):
        data["status"] = "EXPOSED"
    if "result" in obj:
        ns, key = plan["scope"], plan["id"]
        ref = reg.fetch(e, ns, REPORT, key, 1)
        require(
            ref["digest"] == obj["result"]
            and ref["policy"] == plan["policy"]
            and ref["status"] in ("OBSERVED", "HISTORICAL")
            and [
                tuple(r)
                for r in e.db.execute(
                    "SELECT status,digest FROM lab_history WHERE scope=? AND kind=? AND id=?",
                    (ns, REPORT, key),
                )
            ]
            == [("OBSERVED", obj["result"])],
            "invalid skill report",
        )
        raw = reg.read(e.root, ns, obj["result"])
        result = json.loads(raw, object_pairs_hook=reg.unique)
        require(
            result["receipt"] == obj["digest"] and result["scope"] == ns,
            "wrong skill report",
        )
        data["metrics"] = result["metrics"]
    return data


async def evaluate(e, pid, operation, authorize):
    authorize()
    from . import skill_followup

    if operation.action == "evidence":
        require(operation.receipt and operation.sample is None, "receipt only")
        return await skill_followup.report(e, pid, operation.receipt, authorize)
    ns, policy = bound = rag_reports.binding(e, pid)
    with e.lock("skill-trial"):
        # A previous owner cannot still be measuring under the same exclusive lock.
        with e.transaction():
            for (key,) in e.db.execute(
                "SELECT id FROM lab_objects WHERE scope=? AND kind=? AND json_extract(body,'$.status')='STARTED'",
                (ns, KIND),
            ).fetchall():
                _, stale = load(e, ns, key)
                lab_trials.transition(e, pid, ns, KIND, stale, "INTERRUPTED")
        s = operation.sample
        if operation.action == "history":
            require(s is None and operation.receipt is None, "history takes no inputs")
            current_method = await memory.bounded_read(rag_trial.methodology)
            recent = e.db.execute(
                """SELECT id FROM lab_objects WHERE scope=? AND kind=?
              AND json_extract(body,'$.policy')=? ORDER BY json_extract(body,'$.created') DESC LIMIT 10""",
                (ns, KIND, policy),
            )
            items = [public(e, *load(e, ns, row[0])) for row in recent]
            # Read-only projection. Preserve receipts and historical results,
            # including holdouts that cannot run under the current binary.
            for item in items:
                if item["status"] == "READY" and item["methodology"] != current_method:
                    item["status"] = "STALE_METHOD"
            await mark_obsolete(e, pid, items, current_method)
            authorize()
            require(rag_reports.binding(e, pid) == bound, "changed access")
            return {"project": pid, "items": items}
        require(
            s and (operation.receipt is not None) == (operation.action == "run"),
            "missing inputs or receipt",
        )
        identity = contract(e, ns, s)
        key = identity["id"]
        method = await memory.bounded_read(rag_trial.methodology)
        pin, index, fixed, catalog, profile = snapshot(e, pid, s)
        await atlas.validate(e, pid, pin, s.revision)
        cases = cases_for(e, pid, s, index, fixed)
        preview = shadow = observations = None
        if s.candidate:
            shadow = skill_shadow.evidence(e, ns, s, method, policy, catalog)
            preview = skill_shadow.simulate(e, pid, s, index, fixed, cases)
            observations = skill_followup.prepare(
                e, ns, s, index, preview[1], profiles.stored(e, pid)[1], pin[0]
            )
            shadow.update(
                version=token(e, ns, "description", s.candidate.model_dump()),
                skill_bytes_delta=preview[2],
            )
        inputs = packet(cases) if s.npu else []

        def check():
            authorize()
            e.assert_current()
            require(
                rag_reports.binding(e, pid) == bound
                and snapshot(e, pid, s)[3] == catalog,
                "changed catalog",
            )
            if shadow:
                require(
                    skill_shadow.evidence(e, ns, s, method, policy, catalog)["report"]
                    == shadow["report"],
                    "changed source",
                )
                # A scope may move to a type-level path even with the same digest.
                skill_shadow.project_source(e, pid, s, index, fixed)

        check()
        with e.transaction():
            old, obj = load(e, ns, key)
            plan = identity | {
                "protocol": PROTOCOL,
                "scope": ns,
                "policy": policy,
                "category": s.category,
                "agent": s.agent,
                "revision": s.revision,
                "k": s.k,
                "npu": s.npu,
                "profile": profile,
                "methodology": method,
                "catalog": catalog,
                "space": embedding_profiles.SPACE if s.npu else None,
                "created": old["created"] if old else time.time(),
            }
            if shadow:
                plan["shadow"] = shadow
                if old is None or "observations" in old:
                    plan["observations"] = observations
            if not old:
                # The binding includes local_order.enabled. Reserving while
                # disabled would strand the holdout once the owner enabled it.
                require(not s.npu or local_order.enabled(e), "NPU disabled")
                require(
                    operation.action == "register"
                    and not e.db.execute(
                        "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=''", (ns,)
                    ).fetchone(),
                    "missing plan or incompatible restore",
                )
                require(
                    set(plan["holdouts"]).isdisjoint(getattr(e, "skill_explored", ())),
                    "questions already evaluated",
                )
                lab_trials.claim(e, ns, plan["holdouts"], key, exclusive=True)
                obj = {
                    "id": key,
                    "version": 1,
                    "status": "READY",
                    "policy": policy,
                    "created": plan["created"],
                    "digest": reg.put(e.root, ns, reg.encode(plan)),
                }
                reg.register(e, pid, ns, KIND, obj)
            require(
                (old is None or old == plan)
                and (not operation.receipt or obj["digest"] == operation.receipt),
                "different plan",
            )
            if (
                operation.action == "register"
                or obj["status"] != "READY"
                or exposed(e, ns, key)
            ):
                return {"project": pid, "trial": public(e, plan, obj)}
            require(
                not s.npu
                or (
                    local_order.enabled(e)
                    and local_order.present()
                    and embedding_profiles.compatible(e)
                    and not e.options()["paused"]
                ),
                "NPU unavailable",
            )
            started = lab_trials.transition(e, pid, ns, KIND, obj, "STARTED")
        try:
            vectors = {}
            elapsed = None
            if s.npu:

                async def guard():
                    await memory.pre_dispatch(e, pid, pin, s.revision, False)
                    check()

                def before_send():
                    # Final synchronous fence after connect and before the
                    # first byte. No calls to repository commands in the agent.
                    check()
                    require(
                        not e.options()["paused"]
                        and not exposed(e, ns, key)
                        and memory.head(memory.scope(e, pid, False)[2]) == s.revision,
                        "trial no longer eligible",
                    )

                start = time.perf_counter_ns()
                blobs = await memory.leased_embed(
                    e,
                    inputs,
                    scope=(pid, "skill-trial", key),
                    priority=2,
                    guard=guard,
                    before_send=before_send,
                )
                elapsed = round((time.perf_counter_ns() - start) / 1e6, 3)
                vectors = {
                    (r["task"], r["text"]): memory.unpack(b)
                    for r, b in zip(inputs, blobs, strict=True)
                }
            metrics = {
                "eligible_rows": len(cases[0].rows),
                "strategy": "full-text-idf-v1"
                if cases[0].catalog.frequency is not None
                else "top24-only",
                "arms": await memory.bounded_read(
                    assess,
                    cases,
                    index,
                    fixed,
                    vectors,
                    preview,
                    s.candidate.name if s.candidate else None,
                ),
                "batch_ms": elapsed,
                "batch_inputs": len(inputs),
            }
            if shadow:
                metrics["finding"] = skill_shadow.decision(metrics["arms"])
            elif suggestion := skill_shadow.proposal(metrics["arms"]):
                metrics["proposal"] = suggestion
            require(
                method == await memory.bounded_read(rag_trial.methodology),
                "implementation changed",
            )
            await atlas.validate(e, pid, pin, s.revision)
            check()
            with e.transaction():
                require(
                    not exposed(e, ns, key) and load(e, ns, key) == (plan, started),
                    "receipt changed",
                )
                digest = reg.put(
                    e.root,
                    ns,
                    reg.encode(
                        {"scope": ns, "receipt": obj["digest"], "metrics": metrics}
                    ),
                )
                reg.register(
                    e,
                    pid,
                    ns,
                    REPORT,
                    {
                        "id": key,
                        "version": 1,
                        "status": "OBSERVED",
                        "digest": digest,
                        "policy": policy,
                    },
                )
                done = lab_trials.transition(
                    e, pid, ns, KIND, started, "RECORDED", digest
                )
                result = public(e, plan, done)
                if "proposal" in metrics:
                    e.emit(
                        "LAB_OPTIMIZATION_PROPOSED",
                        project=pid,
                        source="lab",
                        payload={
                            "protocol": skill_shadow.METHOD,
                            "stage": "PROPOSED",
                            "reason": "skill_relevance",
                        },
                    )
            started = None
            return {"project": pid, "trial": result}
        finally:
            if started:
                e.assert_current()
                with e.transaction():
                    lab_trials.transition(e, pid, ns, KIND, started, "INTERRUPTED")


def mount(app, e, auth, config):
    @app.post("/api/semantic/{pid}/skill-trial")
    async def trial(pid: str, r: Request):
        def authorize():
            auth.check(r, True)
            config()

        authorize()
        try:
            op = Operation.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            async with rag_compare.exclusive(e):
                return await evaluate(e, pid, op, authorize)
        except atlas.ERRORS:
            raise HTTPException(
                409, "Skill trial unavailable or inputs changed"
            ) from None

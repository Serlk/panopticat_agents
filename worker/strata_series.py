"""Prospective paired Strata evaluation. The operator session stages only keyed commitments."""

import hmac
import json
import math
import re
import secrets
import time
from collections import Counter

from . import lab_metrics, lab_trials, rag_trial, strata_costs
from . import lab_registry as reg
from .policy import require
from .store import bounded_writer

KIND = "strata_series"
SCHEMA = "strata-series-v1"
PAIR = "grounded-pair-v1"
MAX_CASES = 50
MIN_PAIRS = 30


def series_key(salt, ns, series):
    return rag_trial.tag(salt, ns, SCHEMA, series)[:32]


def case_key(series, i):
    return reg.sha(reg.encode([PAIR, series, i]))[:32]


def case_tag(salt, ns, op, plan):
    return {
        "id": plan["id"],
        "binding": plan["binding"],
        "question": rag_trial.tag(salt, ns, "question", rag_trial.normalize(op.query)),
        "label": rag_trial.tag(salt, ns, "strata-case", op.id),
        "control": op.expected.no_answer,
    }


def cohort(e, salt, ns, op, initial, version):
    return rag_trial.tag(
        salt,
        ns,
        "strata-context",
        [
            op.revision,
            op.paths,
            initial[0].pin,
            initial[0].exclude,
            initial[1:],
            version,
            e.cfg.strata.model_dump(
                exclude={"glimmer"} if e.cfg.strata.glimmer is None else set()
            ),
            e.cfg.bound,
        ],
    )


def signed(salt, ns, plan):
    return rag_trial.tag(salt, ns, "strata-manifest", plan)


def load(e, salt, ns, key):
    plan, obj = lab_trials.load(e, ns, key, KIND, SCHEMA, 32768, body_limit=4096)
    if plan is not None:
        require(
            obj["status"] == "READY"
            and hmac.compare_digest(signed(salt, ns, plan), obj["receipt"])
            and 1 <= len(plan["cases"]) <= MAX_CASES,
            "inactive manifest",
        )
        tags = [c["question"] for c in plan["cases"]] + ["series1:" + key]
        n = e.db.execute(
            """SELECT count(*) FROM lab_holdouts WHERE scope=? AND trial=? AND tag IN
                        (SELECT value FROM json_each(?))""",
            (ns, key, json.dumps(tags)),
        ).fetchone()[0]
        require(n == len(tags), "lost series reservation")
    return plan, obj


def compatible(e, salt, ns, op, plan, context, receipt):
    key = series_key(salt, ns, op.series)
    saved, obj = load(e, salt, ns, key)
    if saved is None:
        require(
            receipt is None
            and not e.db.execute(
                "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=?",
                (ns, "series1:" + key),
            ).fetchone(),
            "series unavailable",
        )
        return
    require(
        receipt == obj["digest"]
        and saved["context"] == context
        and op.position < len(saved["cases"])
        and saved["cases"][op.position] == case_tag(salt, ns, op, plan),
        "case outside plan",
    )


async def prepare(e, salt, ns, op, plan, context, draft, verify):
    session, total, prior = draft
    key = series_key(salt, ns, op.series)
    require(1 <= total <= MAX_CASES and op.position < total, "invalid size")
    header = {
        "id": key,
        "scope": ns,
        "protocol": SCHEMA,
        "context": context,
        "total": total,
    }
    # The per-session slot is bounded, single-use and lost safely on restart.
    entry = session.pop("strata_draft", None)
    if op.position == 0:
        require(prior is None, "unexpected draft")
        cases = []
    else:
        require(
            entry
            and entry["header"] == header
            and entry["token"] == prior
            and time.monotonic() < entry["until"]
            and len(entry["cases"]) == op.position,
            "stale draft",
        )
        cases = entry["cases"]
    cases.append(case_tag(salt, ns, op, plan))
    for field in ("question", "label"):
        require(len({case[field] for case in cases}) == len(cases), "duplicate case")
    if len(cases) < total:
        token = secrets.token_hex(16)
        session["strata_draft"] = {
            "header": header,
            "cases": cases,
            "token": token,
            "until": time.monotonic() + 120,
        }
        return {"draft": token}
    manifest = header | {"cases": cases}
    pid = op.project
    async with bounded_writer(e, preflight=verify):
        old, obj = load(e, salt, ns, key)
        if old is not None:
            require(old == manifest, "series changed")
            return {"key": key, "digest": obj["digest"]}
        # Do not retrospectively declare a standalone pilot prospective.
        slots = ["strata1:" + case_key(op.series, i) for i in range(MAX_CASES)]
        require(
            not e.db.execute(
                """SELECT 1 FROM lab_holdouts WHERE scope=?
            AND tag IN (SELECT value FROM json_each(?)) LIMIT 1""",
                (ns, json.dumps(["", *slots])),
            ).fetchone(),
            "series unavailable",
        )
        tags = [c["question"] for c in cases]
        require(
            set(tags).isdisjoint(getattr(e, "atlas_explored", ())), "exposed questions"
        )
        lab_trials.claim(e, ns, [*tags, "series1:" + key], key, exclusive=True)
        digest = reg.put(e.root, ns, reg.encode(manifest))
        reg.register(
            e,
            pid,
            ns,
            KIND,
            {
                "id": key,
                "digest": digest,
                "version": 1,
                "status": "READY",
                "receipt": signed(salt, ns, manifest),
            },
        )
    return {"key": key, "digest": digest}


def listing(e, ns):
    rows = e.db.execute(
        """SELECT CASE WHEN length(CAST(h.id AS blob))=32 THEN CAST(h.id AS blob) END,h.at
        FROM (SELECT * FROM lab_history WHERE scope=? AND kind='strata_series' AND version=1
            AND status='READY' ORDER BY seq DESC LIMIT 10) h JOIN lab_objects o
        ON o.scope=h.scope AND o.id=h.id AND o.kind=h.kind AND o.version=h.version AND o.digest=h.digest
        WHERE CASE WHEN length(CAST(o.body AS blob))<=4096 AND json_valid(o.body)
            THEN json_extract(o.body,'$.status')='READY' ELSE 0 END
        ORDER BY h.seq DESC""",
        (ns,),
    )
    return [
        {"key": key.decode("ascii"), "at": at}
        for key, at in rows
        if isinstance(key, bytes)
        and re.fullmatch(rb"[a-f0-9]{32}", key)
        and lab_metrics.timestamp(at)
    ]


def score(pairs, index, complete):
    # The exact test conditions on the discordant pairs. Marginal Wilson
    # intervals are not confidence intervals for the difference.
    correct = {"EXACT", "CORRECT_REFUSAL"}
    results = [
        tuple(arms[k][index]["outcome"] in correct for k in strata_costs.MODES)
        for arms in pairs
    ]
    wins = results.count((False, True))
    losses = results.count((True, False))
    both = results.count((True, True))
    n = len(pairs)
    discordant = wins + losses
    infer = complete and n >= MIN_PAIRS and index == 0
    return {
        "outcomes": {
            mode: dict(Counter(arms[mode][index]["outcome"] for arms in pairs))
            for mode in strata_costs.MODES
        },
        "wins": wins,
        "losses": losses,
        "both": both,
        "neither": n - wins - losses - both,
        "delta": (wins - losses) / n if n else None,
        "wilson95": {
            mode: lab_metrics.wilson(count, n)
            for mode, count in [("none", both + losses), ("high", both + wins)]
        }
        if infer
        else None,
        "exact_p": min(
            1.0,
            2
            * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
            / (2**discordant),
        )
        if infer
        else None,
    }


def matched_cost(pairs):
    # Include the correction, if any, for each arm. Use the same intersection
    # for both token totals. Reasoning and cache are subsets.
    measured = [
        pair
        for pair in pairs
        if all(
            {"input_tokens", "output_tokens"} <= call.keys()
            for arm in pair.values()
            for call in arm
        )
    ]
    result = {"measured": len(measured)}
    for mode in strata_costs.MODES:
        result[mode] = {
            "latency": lab_metrics.distribution(
                [round(sum(c["ms"] for c in pair[mode]), 3) for pair in pairs]
            ),
            "ms": round(sum(c["ms"] for pair in pairs for c in pair[mode]), 3)
            if pairs
            else None,
            **{
                name: sum(c[name] for pair in measured for c in pair[mode])
                if measured
                else None
                for name in ("input_tokens", "output_tokens")
            },
        }
    return result


def observe(e, ns, salt, case, calls):
    key = case["id"]
    plan, obj = lab_trials.load(
        e, ns, key, strata_costs.KIND, PAIR, 4096, body_limit=16384
    )
    reservation = e.db.execute(
        "SELECT trial FROM lab_holdouts WHERE scope=? AND tag=?", (ns, "strata1:" + key)
    ).fetchone()
    if plan is None:
        require(reservation is None, "lost result")
        return "missing", None
    require(
        reservation and reservation[0] == key and plan["binding"] == case["binding"],
        "wrong result",
    )
    state, entries = strata_costs.read(salt, ns, key, obj["digest"], reg.encode(obj))
    require(state in {"recorded", "started", "interrupted"}, "inactive result")
    # The ledger is independently signed. A damaged answer must not erase a
    # measured expense, but it does exclude this position from paired tests.
    calls.extend(entries)
    if state != "recorded":
        return state, None
    metrics = obj["result"]["metrics"]
    require(
        hmac.compare_digest(
            obj["result"]["receipt"],
            rag_trial.tag(salt, ns, "strata-result", [case["binding"], metrics]),
        ),
        "unverified result",
    )
    if metrics["retrieval"] != "EVIDENCE":
        require(not entries and not metrics["arms"], "unexpected charge")
        return ("empty_control" if case["control"] else "miss"), None
    arms = metrics["arms"]
    require(
        set(arms) == set(strata_costs.MODES)
        and len(entries) == sum(map(len, arms.values())),
        "partial result",
    )
    for item in entries:
        call = arms[item.mode][int(item.correction)]
        require(
            item.reply
            and item.posts == 1
            and item.ms == call["ms"]
            and all(getattr(item, k) == call.get(k) for k in strata_costs.TOKENS),
            "inconsistent expense",
        )
    return "paired", metrics


def report(e, ns, key):
    require(re.fullmatch("[0-9a-f]{32}", key), "invalid series")
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    plan, obj = load(e, salt, ns, key)
    require(plan, "unknown series")
    totals = dict.fromkeys(
        (
            "paired",
            "missing",
            "miss",
            "empty_control",
            "started",
            "interrupted",
            "invalid",
        ),
        0,
    )
    pairs = []
    controls = []
    calls = []
    positions = []
    first_high = 0
    for case in plan["cases"]:
        try:
            state, result = observe(e, ns, salt, case, calls)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            RecursionError,
            OverflowError,
            OSError,
        ):
            positions.append("invalid")
            totals["invalid"] += 1
            continue
        positions.append(state)
        totals[state] += 1
        if result:
            pairs.append(result["arms"])
            if case["control"]:
                controls.append(result["arms"])
            first_high += int(result["order"][0] == "high")
    complete = (
        totals["paired"] + totals["miss"] + totals["empty_control"] == plan["total"]
    )
    return {
        "version": 1,
        "key": key,
        "digest": obj["digest"],
        "total": plan["total"],
        "complete": complete,
        "positions": positions,
        "minimum": MIN_PAIRS,
        **totals,
        "first_high": first_high,
        "controls": len(controls),
        "refusals": {
            stage: score(controls, index, False)
            for stage, index in (("first", 0), ("final", -1))
        },
        "first": score(pairs, 0, complete),
        "final": score(pairs, -1, complete),
        "matched": matched_cost(pairs),
        "spend": {
            mode: strata_costs.summary([c for c in calls if c.mode == mode])
            for mode in strata_costs.MODES
        },
    }

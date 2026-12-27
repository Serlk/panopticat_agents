"""Aggregate recorded usage independently of the bounded event-stream tail."""

import json
import re
import time
from collections import defaultdict

TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,95}")


def codex_usage(e):
    # The cache is a subset of input. NULL means the client sent no measurement.
    row = e.db.execute("""
        WITH c AS (
          SELECT event_type,
          CASE WHEN event_type='TURN_COMPLETED' THEN sanitized_payload ELSE '{}' END AS p
          FROM events WHERE source='codex' AND event_type IN ('TURN_STARTED','TURN_COMPLETED','TOOL_STARTED')
        ), counts AS (
          SELECT event_type,
          CASE WHEN json_type(p,'$.input_tokens')='integer' THEN json_extract(p,'$.input_tokens') END AS i,
          CASE WHEN json_type(p,'$.cached_input_tokens')='integer' THEN json_extract(p,'$.cached_input_tokens') END AS c,
          CASE WHEN json_type(p,'$.output_tokens')='integer' THEN json_extract(p,'$.output_tokens') END AS o
          FROM c
        )
        SELECT count(*) FILTER(WHERE event_type='TURN_STARTED') AS turns,
        count(*) FILTER(WHERE event_type='TURN_COMPLETED') AS completed,
        count(*) FILTER(WHERE event_type='TOOL_STARTED') AS tools,
        count(*) FILTER(WHERE i>=0 OR c>=0 OR o>=0) AS measured,
        sum(i) FILTER(WHERE i>=0) AS input_tokens,
        sum(c) FILTER(WHERE c>=0) AS cached_input_tokens,
        sum(o) FILTER(WHERE o>=0) AS output_tokens FROM counts
    """).fetchone()
    return dict(row)


def tokens(payload, *, limit=10**12):
    if not isinstance(payload, dict):
        return {}
    values = {
        key: payload[key]
        for key in TOKEN_FIELDS
        if type(payload.get(key)) is int and 0 <= payload[key] <= limit
    }
    incoming = values.get("input_tokens")
    cache = values.get("cached_input_tokens")
    if incoming is not None and cache is not None and cache > incoming:
        del values["cached_input_tokens"]
    return values


def record(e, t, result):
    """Persist transport counters on the attempt that actually ran."""
    attempt = t["attempts"][-1]
    provider = attempt["provider"]
    attempt["model"] = model_name(t.get("model"))
    if provider not in {"codex", "strata"}:
        return
    raw = result.get("_usage")
    measured = tokens(raw, limit=8 * 10**12 if provider == "strata" else 10**12)
    if provider == "strata" and isinstance(raw, dict):
        requests = raw.get("requests")
        reported = raw.get("measured_requests")
        if (
            type(requests) is int
            and type(reported) is int
            and 0 <= reported <= requests <= 8
        ):
            measured.update(requests=requests, measured_requests=reported)
    attempt["transport_usage"] = measured
    if provider == "codex" and measured:
        e.emit(
            "TURN_COMPLETED",
            t,
            source="codex",
            payload=measured,
            key=f"{t['task_id']}:usage:{len(t['attempts'])}",
        )


def model_name(value):
    # A CLI without a supported model field leaves the model unknown.
    return value if isinstance(value, str) and LABEL.fullmatch(value) else "UNKNOWN"


def transport_bytes(row):
    # A worker may use more than one provider. Attribute only known transfers.
    return {
        k: row[k]
        for k in ("input_bytes", "output_bytes")
        if type(row.get(k)) is int and row[k] > 0
    }


def breakdown(e):
    """Report observed counters. Missing usage stays null, even for old attempts."""
    rows = {}
    now = time.time()

    def add(project, provider, model, source, count, measured, times=()):
        key = (project or "", provider, model_name(model), source)
        row = rows.setdefault(
            key,
            {
                **dict(zip(("project_id", "provider", "model", "source"), key)),
                "attempts": 0,
                "measured": 0,
                "input_bytes": None,
                "output_bytes": None,
                **dict.fromkeys((*TOKEN_FIELDS, "requests", "measured_requests")),
            },
        )
        if source == "worker":
            stamps = [at for at in times if type(at) in (float, int) and 0 < at <= now]
            row["recent_attempts"] = row.get("recent_attempts", 0) + sum(
                at >= now - 18000 for at in stamps
            )
            row["last_attempt"] = max([row.get("last_attempt") or 0, *stamps]) or None
        row["attempts"] += count
        row["measured"] += int(any(k in measured for k in TOKEN_FIELDS))
        for k, v in measured.items():
            row[k] = (row[k] or 0) + v

    # Worker events also feed the overall Codex card. The attempt ledger takes
    # precedence here and keeps those events out of the interactive totals.
    previous = defaultdict(list)
    for event in e.db.execute("""
        SELECT project_id,task_id,timestamp,sanitized_payload,
               jobs.id IS NOT NULL AS worker
        FROM events LEFT JOIN jobs ON jobs.id=events.task_id
        WHERE source='codex' AND event_type='TURN_COMPLETED'
        AND (jobs.id IS NULL OR events.dedupe IS NULL)
        ORDER BY event_id
    """):
        measured = tokens(json.loads(event["sanitized_payload"]))
        if event["worker"]:
            previous[event["task_id"]].append((event["timestamp"], measured))
        else:
            add(event["project_id"], "codex", None, "chat", 1, measured)

    for task in e.all():
        project = task["project"]
        owner = task.get("owner")
        attempts = task.get("attempts")
        if not attempts:
            # Older jobs recorded the lifecycle without a separate attempt ledger.
            count = sum(step[1] == "RUNNING" for step in task.get("history", []))
            if count and owner and owner != "unassigned":
                add(
                    project,
                    owner,
                    task.get("model"),
                    "worker",
                    count,
                    transport_bytes(task),
                    (step[0] for step in task["history"] if step[1] == "RUNNING"),
                )
            continue

        for index, attempt in enumerate(attempts):
            provider = attempt["provider"]
            model = attempt.get("model")
            if model is None and index == len(attempts) - 1 and provider == owner:
                model = task.get("model")
            measured = attempt.get("transport_usage")
            if measured is None and provider == "codex" and attempt.get("end"):
                # Older workers emitted usage after finishing the attempt.
                cutoff = (
                    attempts[index + 1]["at"]
                    if index + 1 < len(attempts)
                    else float("inf")
                )
                measured = next(
                    (
                        counts
                        for timestamp, counts in reversed(
                            previous.get(task["task_id"], [])
                        )
                        if attempt["at"] <= timestamp < cutoff
                    ),
                    None,
                )
            transfer = transport_bytes(attempt)
            if not transfer and len(attempts) == 1:
                transfer = transport_bytes(task)
            add(
                project,
                provider,
                model,
                "worker",
                1,
                (measured or {}) | transfer,
                (attempt.get("at"),),
            )

    return [rows[key] for key in sorted(rows)]


def comparison(jobs):
    """Estimate *worker Codex* displacement only on a matched, verified subset."""
    from statistics import median

    from . import supervision

    stats = {}
    groups = defaultdict(list)
    candidates = []
    review_costs = defaultdict(list)
    for job in jobs:
        pid = job["project"]
        row = stats.setdefault(
            pid,
            {
                "project_id": pid,
                "delegated": 0,
                "matched": 0,
                "baseline": 0,
                "actual": 0,
                "reviews": 0,
                "measured_reviews": 0,
                "review_tokens": 0,
                "fallbacks": 0,
                "measured_fallbacks": 0,
                "fallback_tokens": 0,
            },
        )
        attempts = job.get("attempts") or []
        link = job.get("advisory") or {}
        external = False
        direct = []
        for a in attempts:
            if a["provider"] != "codex":
                external = True
                continue
            measured = tokens(a.get("transport_usage"))
            cost = (
                measured["input_tokens"] + measured["output_tokens"]
                if {"input_tokens", "output_tokens"} <= measured.keys()
                else None
            )
            direct.append(cost)
            if link:
                review_costs[link["source"]].append(cost)
            purpose = (
                "review"
                if link or job.get("role") in ("code_reviewer", "security_reviewer")
                else "fallback"
                if external
                else None
            )
            if purpose:
                row[purpose + "s"] += 1
                if cost is not None:
                    row["measured_" + purpose + "s"] += 1
                    row[purpose + "_tokens"] += cost
        if (
            link
            or job.get("triage")
            or job.get("order_digest")
            or job.get("role") in ("code_reviewer", "security_reviewer")
            or not attempts
        ):
            continue
        if attempts[0]["provider"] != "codex":
            row["delegated"] += 1
        if (
            job.get("kind") not in (*supervision.READ, "task")
            or job.get("cleaned")
            or job.get("local_only")
        ):
            continue
        group = (
            pid,
            job["kind"],
            job.get("role"),
            job.get("category"),
            job.get("complexity"),
            job.get("risk"),
            job.get("mode"),
            bool(job.get("static_read")),
            len(job.get("paths", [])),
        )
        if None in direct or not all(a.get("end") for a in attempts):
            continue
        if external:
            if attempts[0]["provider"] != "codex" and supervision.outcome(job) == 1:
                candidates.append((group, job, sum(direct)))
        elif (
            (
                job.get("status") == "COMPLETED"
                and job["kind"] in supervision.READ
                and len(attempts) == 1
                and attempts[0].get("failed") is False
                and supervision.rating(job) != -1
            )
            or job["kind"] == "task"
            and supervision.outcome(job) == 1
        ):
            groups[group].append(sum(direct))
    baselines = {
        key: round(median(costs)) for key, costs in groups.items() if len(costs) >= 3
    }
    for group, job, cost in candidates:
        reviews = review_costs[job["task_id"]]
        if (
            group not in baselines
            or None in reviews
            or (job.get("codex_rating") and not reviews)
        ):
            continue
        row = stats[group[0]]
        row["matched"] += 1
        row["actual"] += cost + sum(reviews)
        row["baseline"] += baselines[group]
    return list(stats.values())


def rag_report(e, jobs):
    """Separate measured spend from the effectiveness of context selection."""
    from statistics import median

    from . import supervision

    stats = {}
    groups = defaultdict(lambda: [[], []])

    def row(pid):
        return stats.setdefault(
            pid,
            dict.fromkeys(
                (
                    "files",
                    "ready",
                    "skipped",
                    "pending",
                    "units",
                    "vectors",
                    "requests",
                    "npu",
                    "cache",
                    "milliseconds",
                    "hits",
                    "bytes",
                    "worker",
                    "chat",
                    "mcp",
                    "selected",
                    "candidates",
                    "attempts",
                    "measured",
                    "input",
                    "output",
                    "calls",
                    "repeated",
                    "with_context",
                    "without_context",
                    "unknown",
                    "matched",
                    "baseline",
                    "actual",
                    "verified",
                    "rejected",
                ),
                0,
            )
            | {"project": pid, "revision": None, "checked": None, "kinds": {}},
        )

    for (
        record
    ) in e.db.execute("""SELECT p.project,p.revision,p.checked,p.total,p.skipped,
        COUNT(*) FILTER(WHERE f.state='pending') AS pending,
        COUNT(*) FILTER(WHERE f.state='skipped') AS ignored,
        COUNT(*) FILTER(WHERE f.state='ready') AS ready
        FROM rag_projects p LEFT JOIN rag_files f USING(project) GROUP BY p.project"""):
        row(record["project"]).update(
            revision=record["revision"],
            checked=record["checked"],
            files=record["total"] + record["skipped"],
            skipped=record["skipped"] + record["ignored"],
            pending=record["pending"],
            ready=record["ready"],
        )
    for pid, kind, n, encoded in e.db.execute(
        "SELECT project,kind,COUNT(*),COUNT(*) FILTER(WHERE length(vector)=1024) FROM rag_units GROUP BY project,kind"
    ):
        r = row(pid)
        r["units"] += n
        r["vectors"] += encoded
        r["kinds"][kind] = n
    for event in e.db.execute("""SELECT project_id,json_extract(sanitized_payload,'$.surface') AS surface,
      count(*) AS requests,sum(json_extract(sanitized_payload,'$.mode')='NPU') AS npu,
      sum(json_extract(sanitized_payload,'$.mode')='CACHE') AS cache,
      sum(json_extract(sanitized_payload,'$.duration_ms')) AS milliseconds,
      sum(json_extract(sanitized_payload,'$.selected')>0) AS hits,
      sum(json_extract(sanitized_payload,'$.selected')) AS selected,
      sum(json_extract(sanitized_payload,'$.candidates')) AS candidates,
      sum(json_extract(sanitized_payload,'$.bytes')) AS bytes
      FROM events WHERE event_type='RAG_CONTEXT' AND source='memory'
      GROUP BY project_id,surface"""):
        r = row(event["project_id"])
        for k in (
            "requests",
            "npu",
            "cache",
            "milliseconds",
            "hits",
            "bytes",
            "selected",
            "candidates",
        ):
            r[k] += event[k] or 0
        if event["surface"] in ("worker", "chat", "mcp"):
            r[event["surface"]] += event["requests"]
    for t in jobs:
        attempts = t.get("attempts", [])
        if t.get("advisory") or t.get("order_digest") or t.get("triage"):
            continue
        r = row(t["project"])
        for a in attempts:
            info = a.get("rag")
            if info is None:
                r["unknown"] += 1
                continue
            r["attempts"] += 1
            r["calls"] += info.get("tool_calls", 0)
            r["repeated"] += info.get("repeated_pages", 0)
            selected = bool(info["selected"])
            r["with_context" if selected else "without_context"] += 1
            data = tokens(a.get("transport_usage"))
            if not {"input_tokens", "output_tokens"} <= data.keys():
                continue
            r["measured"] += 1
            r["input"] += data["input_tokens"]
            r["output"] += data["output_tokens"]
            # Compare only explicit disabled runs vs successful insertions.
            # An empty selection or hardware failure isn't a control group.
            if (
                (not selected and info["mode"] != "DISABLED")
                or len(attempts) != 1
                or not a.get("end")
                or a.get("failed") is not False
                or t.get("status") not in {"APPLIED", "COMPLETED"}
                or t.get("cleaned")
            ):
                continue
            outcome = supervision.outcome(t)
            if outcome in (-1, 1):
                r["verified" if outcome == 1 else "rejected"] += 1
            if (
                outcome == -1
                or not a.get("model")
                or a["model"] == "UNKNOWN"
                or t.get("kind") == "task"
                and outcome != 1
            ):
                continue
            key = (
                t["project"],
                a["provider"],
                a["model"],
                t.get("category"),
                t.get("role"),
                t.get("kind"),
                t.get("complexity"),
                t.get("risk"),
                t.get("mode"),
                bool(t.get("static_read")),
                len(t.get("paths", [])),
            )
            groups[key][int(selected)].append(
                data["input_tokens"] + data["output_tokens"]
            )
    for group, (off, on) in groups.items():
        if min(len(off), len(on)) >= 3:
            r = stats[group[0]]
            r["matched"] += len(on)
            r["actual"] += sum(on)
            r["baseline"] += round(median(off) * len(on))
    return list(stats.values())

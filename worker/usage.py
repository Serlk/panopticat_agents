"""Aggregate recorded usage independently of the bounded event-stream tail."""

import json
import re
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

    def add(project, provider, model, source, count, measured):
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
            add(project, provider, model, "worker", 1, (measured or {}) | transfer)

    return [rows[key] for key in sorted(rows)]

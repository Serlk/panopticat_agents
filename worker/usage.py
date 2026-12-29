"""Aggregate recorded usage independently of the bounded event-stream tail."""

import json
import re
import time
from collections import defaultdict
from typing import NamedTuple

from . import delivery, strata_metrics
from .policy import SENSITIVE_PATTERN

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
          coalesce(json_extract(p,'$.worker_started'),0) AS starts,
          coalesce(json_extract(p,'$.worker_completed'),1) AS completions,
          json_extract(p,'$.worker_measured') AS reported,
          coalesce(json_extract(p,'$.worker_partial'),0) AS partial,
          CASE WHEN json_type(p,'$.input_tokens')='integer' THEN json_extract(p,'$.input_tokens') END AS i,
          CASE WHEN json_type(p,'$.cached_input_tokens')='integer' THEN json_extract(p,'$.cached_input_tokens') END AS c,
          CASE WHEN json_type(p,'$.output_tokens')='integer' THEN json_extract(p,'$.output_tokens') END AS o
          FROM c
        )
        SELECT count(*) FILTER(WHERE event_type='TURN_STARTED') + coalesce(sum(starts),0) AS turns,
        coalesce(sum(completions) FILTER(WHERE event_type='TURN_COMPLETED'),0) AS completed,
        coalesce(sum(partial),0) AS partial_attempts,
        count(*) FILTER(WHERE event_type='TOOL_STARTED') AS tools,
        coalesce(sum(coalesce(reported,1)) FILTER(WHERE i>0 OR o>0),0) AS measured,
        sum(i) FILTER(WHERE i>=0 AND (i>0 OR o>0)) AS input_tokens,
        sum(c) FILTER(WHERE c>=0 AND (i>0 OR o>0) AND (i IS NULL OR c<=i)) AS cached_input_tokens,
        sum(o) FILTER(WHERE o>=0 AND (i>0 OR o>0)) AS output_tokens FROM counts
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


def codex_counts(raw):
    """Usage::default is indistinguishable from an entirely zero snapshot."""
    data = tokens(raw)
    return data if data.get("input_tokens") or data.get("output_tokens") else {}


def codex_turns(out, *, interrupted=False):
    """Count bounded top-level exec JSONL completions, never agent messages."""
    counts = {}
    pending = False
    started = completed = reported = 0
    partial = interrupted
    for line in out.split(b"\n"):
        if b'"turn.' not in line:
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            partial = True
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.failed":
            partial = True
            break
        if kind == "turn.started":
            started += 1
            partial |= pending
            pending = True
        if kind != "turn.completed":
            continue
        if completed and not pending:
            # No new turn boundary. A replay is not a second measurement.
            partial = True
            continue
        pending = False
        completed += 1
        row = codex_counts(event.get("usage"))
        # In Codex 0.177.4 usage_from_last_total reads thread totals, or
        # Usage::default() when the transport has supplied no counts. A fresh
        # ephemeral exec normally completes exactly one turn. Never sum two
        # snapshots of the same counters or credit an all-zero placeholder.
        if not row:
            partial = True
            continue
        if counts and all(
            row.get(k, 0) <= counts.get(k, 0) for k in ("input_tokens", "output_tokens")
        ):
            partial = True
            continue
        reported += 1
        partial |= not {"input_tokens", "output_tokens"} <= row.keys()
        if any(value < counts.get(k, 0) for k, value in row.items()):
            partial = True
        for key, value in row.items():
            counts[key] = max(counts.get(key, 0), value)
    if completed and (started or completed > 1 or not counts):
        counts.update(
            worker_started=started, worker_completed=completed, worker_measured=reported
        )
    if counts and (partial or pending):
        counts["partial"] = True
    return counts


class PendingMeter:
    """Only numeric telemetry and typed evidence may survive a writer timeout."""

    def __init__(self):
        self.raw = {}
        self.returned_at = None

    def capture(self, raw):
        from .codex_request import Evidence

        if not isinstance(raw, dict):
            return
        self.raw = {
            k: raw[k]
            for k in (
                *TOKEN_FIELDS,
                "requests",
                "measured_requests",
                "complete_requests",
                "worker_started",
                "worker_completed",
                "worker_measured",
            )
            if type(raw.get(k)) is int and 0 <= raw[k] <= 8 * 10**12
        }
        if raw.get("partial") is True:
            self.raw["partial"] = True
        for key, kind in (
            ("request_evidence", Evidence),
            ("client_model", ClientModel),
            ("strata_metrics", strata_metrics.Metrics),
        ):
            if isinstance(raw.get(key), kind):
                self.raw[key] = raw[key]

    def strata_prefix(self, e, t, raw):
        # A later workspace call may save this prefix before the next POST.
        # Until the invocation ends, no whole-attempt evidence is available.
        self.capture(raw)
        record(e, t, {"_usage": self.raw | {"partial": True}})

    def publish(self, e, t):
        if self.raw or self.returned_at is not None:
            if t["owner"] == "strata" and self.raw:
                t["attempts"][-1].pop("usage_incomplete", None)
            record(e, t, {"_usage": self.raw.copy()})
        if self.returned_at is not None:
            delivery.reply(e, t, self.returned_at)


def record(e, t, result):
    """Persist transport counters on the attempt that actually ran."""
    attempt = t["attempts"][-1]
    provider = attempt["provider"]
    attempt["model"] = model_name(t.get("model"))
    raw = result.get("_usage")
    if provider in {"kimi", "strata"} and isinstance(raw, dict):
        proof = raw.pop("client_model", None)
        if (
            isinstance(proof, ClientModel)
            and proof.source == {"kimi": "CLI", "strata": "HTTP"}[provider]
        ):
            attempt["request_model"] = safe_model(proof.name)
        if raw.get("partial") is True:
            attempt.pop("request_model", None)
    if provider not in {"codex", "strata"}:
        return
    measured = tokens(raw, limit=8 * 10**12 if provider == "strata" else 10**12)
    if provider == "strata" and isinstance(raw, dict):
        metrics = raw.get("strata_metrics")
        if isinstance(metrics, strata_metrics.Metrics):
            attempt["strata_metrics"] = metrics.counters()
        requests = raw.get("requests")
        reported = raw.get("measured_requests")
        if (
            type(requests) is int
            and type(reported) is int
            and 0 <= reported <= requests <= 8
        ):
            measured.update(requests=requests, measured_requests=reported)
            full = raw.get("complete_requests")
            if type(full) is int and 0 <= full <= reported:
                measured["complete_requests"] = full
    if isinstance(raw, dict) and raw.get("partial") is True:
        attempt["usage_incomplete"] = True
    attempt["transport_usage"] = measured
    if provider == "codex" and isinstance(raw, dict):
        from .codex_request import Evidence

        # A JSON answer can never instantiate this trusted local value.
        proof = raw.pop("request_evidence", None)
        if isinstance(proof, Evidence):
            attempt.update(request_model=proof.model, request_count=proof.requests)
        payload = dict(measured)
        keys = ("worker_started", "worker_completed", "worker_measured")
        if (
            all(type(raw.get(k)) is int and 0 <= raw[k] <= 10**6 for k in keys)
            and 0 < raw["worker_completed"]
            and raw["worker_measured"] <= raw["worker_completed"]
        ):
            payload.update({k: raw[k] for k in keys})
        if not payload:
            return
        if attempt.get("usage_incomplete"):
            payload["worker_partial"] = 1
        e.emit(
            "TURN_COMPLETED",
            t,
            source="codex",
            payload=payload,
            key=f"{t['task_id']}:usage:{len(t['attempts'])}",
        )


def model_name(value):
    # A CLI without a supported model field leaves the model unknown.
    return value if isinstance(value, str) and LABEL.fullmatch(value) else "UNKNOWN"


MODEL_ID = re.compile(r"(?:kimi-code/)?[a-zA-Z0-9][a-zA-Z0-9._+-]{0,94}")


def safe_model(value):
    name = model_name(value)
    if (
        not MODEL_ID.fullmatch(name)
        or name.lower().endswith(".gguf")
        or SENSITIVE_PATTERN.search(name.encode())
    ):
        return "UNKNOWN"
    return name


class ClientModel(NamedTuple):
    source: str
    name: str


class Attribution(NamedTuple):
    assigned: str
    observed: str
    evidence: str
    comparison: str


def attribution(a):
    """Public, bounded client evidence. No output text or current task defaults."""
    from .codex_request import MAX_CALLS, valid_model

    assigned = safe_model(a.get("assigned_model"))
    observed = "UNKNOWN"
    source = "NONE"
    pid = a.get("provider")
    if pid == "codex":
        name = a.get("request_model")
        n = a.get("request_count")
        if type(n) is int and 1 <= n <= MAX_CALLS and measurement(a)[1]:
            if name == "MIXED" and n >= 2:
                return Attribution(assigned, "UNKNOWN", "HOOK", "MIXED")
            if valid_model(name) and safe_model(name) != "UNKNOWN":
                observed, source = name, "HOOK"
    elif pid == "kimi":
        name = safe_model(a.get("request_model"))
        if re.fullmatch("kimi-code/[a-z0-9.-]+", name):
            observed, source = name, "CLI"
    elif pid == "strata":
        raw = a.get("transport_usage")
        count = raw.get("requests") if isinstance(raw, dict) else None
        name = safe_model(a.get("request_model"))
        if (
            type(count) is int
            and 1 <= count <= 8
            and name != "UNKNOWN"
            and not a.get("usage_incomplete")
        ):
            observed, source = name, "HTTP"
    if observed == "UNKNOWN":
        status = "ASSIGNED_ONLY" if assigned != "UNKNOWN" else "UNKNOWN"
    elif assigned == "UNKNOWN":
        status = "OBSERVED_ONLY"
    else:
        status = "MATCH" if observed == assigned else "MISMATCH"
    return Attribution(assigned, observed, source, status)


def conflict(a):
    return attribution(a).comparison in ("MIXED", "MISMATCH")


def attempt_view(a):
    value, complete = measurement(a)
    metrics = strata_metrics.observed(a)
    return delivery.history(a) | {
        **({"strata_metrics": metrics} if metrics else {}),
        "attribution": attribution(a)._asdict(),
        "tokens": value,
        "complete": complete,
    }


def requested_model(a):
    """Client-side model of a fully observed Codex invocation, never an assignment."""
    from .codex_request import MAX_CALLS, valid_model

    if (
        a.get("provider") == "codex"
        and a.get("assigned_model") == "UNKNOWN"
        and a.get("model") == "UNKNOWN"
        and a.get("failed") is False
        and valid_model(a.get("request_model"))
        and safe_model(a.get("request_model")) != "UNKNOWN"
        and type(a.get("request_count")) is int
        and 1 <= a["request_count"] <= MAX_CALLS
        and measurement(a)[1]
    ):
        return a["request_model"]
    return None


def request_label(attempt):
    # Reserved analytical label. A colon is not accepted in assignment IDs
    # by lab_metrics.MODEL_ID, so these rows cannot select a shadow policy.
    name = requested_model(attempt)
    return "request:" + name if name else None


def transport_bytes(row):
    # A worker may use more than one provider. Attribute only known transfers.
    return {
        k: row[k]
        for k in ("input_bytes", "output_bytes")
        if type(row.get(k)) is int and row[k] > 0
    }


def measurement(a):
    raw = a.get("transport_usage")
    counts = (
        codex_counts(raw)
        if a.get("provider") == "codex"
        else tokens(raw, limit=8 * 10**12)
    )
    complete = (
        not a.get("usage_incomplete")
        and {"input_tokens", "output_tokens"} <= counts.keys()
    )
    if complete and {"requests", "measured_requests", "complete_requests"}.intersection(
        raw
    ):
        requests = raw.get("requests")
        reported = raw.get("measured_requests")
        # A legacy aggregate with both keys may contain separate one-sided
        # reports. Only a single reply is unambiguous without the new count.
        full = raw.get("complete_requests", 1 if requests == 1 else None)
        complete = (
            all(type(x) is int for x in (requests, reported, full))
            and 0 < requests == reported == full <= 8
        )
    observed = [counts[k] for k in ("input_tokens", "output_tokens") if k in counts]
    return (sum(observed) if observed else None), complete


def with_legacy_counts(attempt, attempts, index, events):
    """Recover one unambiguous report. Old workers could emit it after end."""
    if (
        attempt.get("transport_usage") is not None
        or attempt.get("provider") != "codex"
        or not attempt.get("end")
    ):
        return attempt
    start = attempt.get("at")
    cutoff = attempts[index + 1].get("at") if index + 1 < len(attempts) else 10**12
    if (
        type(start) not in (int, float)
        or type(cutoff) not in (int, float)
        or not 0 < start < cutoff <= 10**12
    ):
        return attempt
    report = None
    for at, payload in events:
        if (
            type(at) in (float, int)
            and start <= at < cutoff
            and isinstance(payload, dict)
        ):
            candidate = (codex_counts(payload), payload.get("usage_incomplete") is True)
            if report is not None and candidate != report:
                return attempt
            report = candidate
    if report is None:
        return attempt
    return attempt | {
        "transport_usage": report[0],
        "usage_incomplete": bool(attempt.get("usage_incomplete")) or report[1],
    }


CONSULTATIONS = ("ask_qwen", "memory_answer", "strata_evaluation")


def consultation(model, raw):
    """Project only adapter counters. Never serialize requests, responses or trial controls."""
    from .strata_profiles import DEPLOYMENTS

    attempt = {"provider": "strata"}
    record(None, {"attempts": [attempt], "model": model}, {"_usage": raw.copy()})
    metrics = strata_metrics.observed(attempt)
    counts = attempt["transport_usage"]
    # A reservation may be withdrawn between the budget check and HTTP.
    if metrics and not metrics["posts"] and not metrics["replies"]:
        counts = {"requests": 0, "complete_requests": 0, "measured_requests": 0}
    return {
        "version": 1,
        "assigned": model if model in DEPLOYMENTS else "UNKNOWN",
        "requested": attempt.get("request_model")
        if attempt.get("request_model") in DEPLOYMENTS
        else None,
        "partial": bool(attempt.get("usage_incomplete")),
        "counts": counts,
        "metrics": metrics,
    }


def consultations(db, *, control):
    """Each completed tool invocation counts once, including retries, never as a job."""
    from .strata_profiles import DEPLOYMENTS

    for project, data in db.execute("""
        SELECT project_id,sanitized_payload FROM events
        WHERE source='strata' AND agent_id='strata' AND event_type='TOOL_COMPLETED' AND task_id IS NULL
          AND project_id IS NOT NULL AND length(sanitized_payload) <= 4096
    """):
        try:
            event = json.loads(data)
        except (ValueError, TypeError, RecursionError):
            continue
        if not isinstance(event, dict) or event.get("tool") not in CONSULTATIONS:
            continue
        if not control and event["tool"] == "strata_evaluation":
            continue
        raw = event.get("usage")
        attempt = {"provider": "strata", "usage_incomplete": True}
        if (
            isinstance(raw, dict)
            and type(raw.get("version")) is int
            and raw["version"] == 1
        ):
            for field, key in (
                ("assigned", "assigned_model"),
                ("requested", "request_model"),
            ):
                if isinstance(raw.get(field), str) and raw[field] in DEPLOYMENTS:
                    attempt[key] = raw[field]
            counts = raw.get("counts")
            if isinstance(counts, dict):
                calls = tuple(
                    counts.get(k)
                    for k in ("requests", "measured_requests", "complete_requests")
                )
                values = tokens(counts)
                if (
                    all(type(n) is int for n in calls)
                    and 0 <= calls[2] <= calls[1] <= calls[0] <= 1
                    and calls[1] == int(bool(values))
                    and calls[2]
                    == int({"input_tokens", "output_tokens"} <= values.keys())
                ):
                    attempt["transport_usage"] = values | dict(
                        zip(
                            ("requests", "measured_requests", "complete_requests"),
                            calls,
                            strict=True,
                        )
                    )
                    attempt["usage_incomplete"] = raw.get("partial") is not False
            attempt["strata_metrics"] = raw.get("metrics")
        yield project, event["tool"], attempt


def triage_binding(t):
    """Match one stable task identity even after a new revision or cleanup."""
    from . import trees

    return trees.digest(
        ["p100-meter-v1", t["project"], t["task_id"], t["root"], t["created"]]
    )


TRIAGE_SQL = """
    SELECT c.project_id,c.task_id,c.event_id,
           CASE WHEN length(CAST(c.sanitized_payload AS BLOB))<=1024 THEN c.sanitized_payload END,
           CASE WHEN length(CAST(f.sanitized_payload AS BLOB))<=1024 THEN f.sanitized_payload END
    FROM events c LEFT JOIN events f ON f.dedupe=('p100-finish:' || c.event_id)
      AND f.project_id=c.project_id AND f.task_id=c.task_id AND f.event_id>c.event_id
      AND f.source='p100' AND f.agent_id='p100' AND f.event_type='TOOL_COMPLETED'
    WHERE c.source='p100' AND c.agent_id='p100' AND c.event_type='P100_TRIAGE_STARTED'
      AND c.task_id IS NOT NULL AND c.project_id IS NOT NULL
"""


def _payload(raw):
    try:
        data = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _p100_counts(event):
    return {
        k: v
        for k, v in tokens(event).items()
        if k in ("input_tokens", "output_tokens")
        and v <= (128 if k == "output_tokens" else 4096)
    }


def p100_runtime(value):
    if isinstance(value, str) and re.fullmatch(r"p100-v1:[0-9a-f]{64}", value):
        return value
    return None


class TriageLimit(ValueError):
    """The project ledger must not silently truncate diagnostic costs."""


def triage_calls(db, project=None, *, limit=None):
    """One durable lease, at most one finish. Never infer a join by time."""
    sql, args = (
        (TRIAGE_SQL, ())
        if project is None
        else (TRIAGE_SQL + " AND c.project_id=?", (project,))
    )
    if limit is not None:
        sql += " LIMIT ?"
        args += (limit + 1,)
    for i, (pid, tid, ticket, start, end) in enumerate(db.execute(sql, args)):
        if limit is not None and i >= limit:
            raise TriageLimit("history too large")
        reference = _payload(start).get("replay")
        binding = reference.get("binding") if isinstance(reference, dict) else None
        if not isinstance(binding, str) or not re.fullmatch("[0-9a-f]{64}", binding):
            # Legacy completions have no task id. Keep them in the top-level
            # totals only. Their originating workflow has a coverage gap.
            if project is not None:
                yield pid, tid, None, "UNKNOWN", {}, False, None
            continue
        row = _payload(end)
        link = row.get("replay")
        valid = (
            row.get("tool") == "p100_brief"
            and row.get("automatic") is True
            and isinstance(link, dict)
            and type(link.get("ticket")) is int
            and link["ticket"] == ticket
        )
        status = row.get("status") if valid else None
        # These replies can only precede generation. Cooling and telemetry
        # errors can also happen AFTER a request, so remain unmeasured.
        if status in ("locked", "cooldown", "busy", "ram"):
            continue
        if status == "ok":
            yield (
                pid,
                tid,
                binding,
                "gpt-oss:20b",
                _p100_counts(row),
                row.get("released") is False,
                p100_runtime(link.get("runtime"))
                if row.get("action") == "extract" and type(row.get("released")) is bool
                else None,
            )
        else:
            yield pid, tid, binding, "UNKNOWN", {}, bool(status), None


def breakdown(e, *, control=False):
    """Report observed counters. Missing usage stays null, even for old attempts."""
    rows = {}
    now = time.time()

    def add(
        project,
        provider,
        model,
        source,
        count,
        measured,
        times=(),
        *,
        partial=False,
        attempt=None,
    ):
        pair = attribution(attempt or {})
        requested = pair.observed if pair.observed != "UNKNOWN" else None
        label = requested or (
            pair.assigned
            if attempt and "assigned_model" in attempt
            else safe_model(model)
        )
        if (
            source in ("p100_brief", "p100_auto")
            and provider == "p100"
            and model == "gpt-oss:20b"
        ):
            label = model
        if pair.comparison == "MIXED":
            label = "UNKNOWN"
        key = (
            project or "",
            provider,
            label,
            source,
            pair,
        )
        row = rows.setdefault(
            key,
            {
                **dict(
                    zip(
                        ("project_id", "provider", "model", "source"),
                        key[:4],
                        strict=True,
                    )
                ),
                **({"model_source": "request"} if requested else {}),
                **(
                    {"attribution": pair._asdict()}
                    if source == "worker" or source in CONSULTATIONS
                    else {}
                ),
                "attempts": 0,
                "measured": 0,
                "complete": 0,
                "input_bytes": None,
                "output_bytes": None,
                **dict.fromkeys(
                    (
                        *TOKEN_FIELDS,
                        "requests",
                        "measured_requests",
                        "complete_requests",
                    )
                ),
            },
        )
        if provider == "codex":
            measured = codex_counts(measured) | transport_bytes(measured)
        if provider == "strata" and attempt:
            strata_metrics.accumulate(row, attempt)
        if source == "worker":
            delivery.record(row, attempt or {}, count)
            stamps = [at for at in times if type(at) in (float, int) and 0 < at <= now]
            row["recent_attempts"] = row.get("recent_attempts", 0) + sum(
                at >= now - 18000 for at in stamps
            )
            row["last_attempt"] = max([row.get("last_attempt") or 0, *stamps]) or None
        row["attempts"] += count
        row["measured"] += int(any(k in measured for k in TOKEN_FIELDS))
        row["complete"] += int(
            measurement({"transport_usage": measured, "usage_incomplete": partial})[1]
        )
        for k, v in measured.items():
            row[k] = (row[k] or 0) + v

    for project, _, _, model, counters, _, _ in triage_calls(e.db):
        add(
            project, "p100", model, "p100_auto", 1, counters, partial=model == "UNKNOWN"
        )

    # Manual requests and old unlinked completions have no task ID.
    for project, data in e.db.execute("""
        SELECT project_id,sanitized_payload FROM events
        WHERE source='p100' AND agent_id='p100' AND event_type='TOOL_COMPLETED' AND task_id IS NULL
          AND project_id IS NOT NULL AND length(sanitized_payload) <= 1024
    """):
        event = _payload(data)
        if (
            event.get("tool") != "p100_brief"
            or event.get("status") not in ("ok", "unconfirmed", "incomplete")
            or "replay" in event
        ):
            continue
        known = event["status"] == "ok"
        add(
            project,
            "p100",
            "gpt-oss:20b" if known else None,
            "p100_auto" if event.get("automatic") is True else "p100_brief",
            1,
            _p100_counts(event) if known else {},
            partial=not known,
        )

    for project, tool, attempt in consultations(e.db, control=control):
        add(
            project,
            "strata",
            None,
            tool,
            1,
            attempt.get("transport_usage", {}),
            partial=attempt["usage_incomplete"],
            attempt=attempt,
        )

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
        payload = json.loads(event["sanitized_payload"])
        measured = codex_counts(payload)
        if event["worker"]:
            previous[event["project_id"], event["task_id"]].append(
                (event["timestamp"], payload)
            )
        else:
            add(
                event["project_id"],
                "codex",
                None,
                "chat",
                1,
                measured,
                partial=payload.get("usage_incomplete") is True,
            )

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
            attempt = with_legacy_counts(
                attempt, attempts, index, previous.get((project, task["task_id"]), ())
            )
            measured = attempt.get("transport_usage")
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
                partial=attempt.get("usage_incomplete", False),
                attempt=attempt,
            )

    return [rows[key] for key in sorted(rows)]


def comparison(jobs, *, pins=None):
    from . import displacement

    return displacement.comparison(jobs, pins=pins)


def rag_report(e, jobs):
    """Separate measured spend from the effectiveness of context selection."""
    from statistics import median

    from . import attempt_environment, folder_index, lab_metrics, supervision

    stats = {}
    groups = defaultdict(lambda: [[], []])
    uncertain = set()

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
                    "shared",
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
                    "partial",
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

    # Internal folder namespaces must not appear as separate projects. A
    # newly created repository can coexist with the previous snapshot until
    # reconciliation, so only account for the newest snapshot of either kind.
    active = {}
    for (
        record
    ) in e.db.execute("""SELECT p.project,p.revision,p.checked,p.total,p.skipped,
        COUNT(*) FILTER(WHERE f.state='pending') AS pending,
        COUNT(*) FILTER(WHERE f.state='skipped') AS ignored,
        COUNT(*) FILTER(WHERE f.state='ready') AS ready
        FROM rag_projects p LEFT JOIN rag_files f USING(project) GROUP BY p.project ORDER BY p.checked"""):
        source = record["project"]
        pid = source.removeprefix(folder_index.PREFIX)
        active[pid] = source
        row(pid).update(
            source_kind="folder" if pid != source else "git",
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
        project = pid.removeprefix(folder_index.PREFIX)
        if active.get(project) != pid:
            continue
        r = row(project)
        r["units"] += n
        r["vectors"] += encoded
        r["kinds"][kind] = n
    for event in e.db.execute("""SELECT project_id,json_extract(sanitized_payload,'$.surface') AS surface,
      count(*) AS requests,sum(json_extract(sanitized_payload,'$.mode')='NPU') AS npu,
      sum(json_extract(sanitized_payload,'$.mode')='CACHE') AS cache,
      sum(json_extract(sanitized_payload,'$.mode')='SHARED' AND json_extract(sanitized_payload,'$.surface')='mcp') AS shared,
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
            "shared",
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
            observed, complete = measurement(a)
            if observed is None:
                continue
            data = tokens(a.get("transport_usage"), limit=8 * 10**12)
            r["input"] += data.get("input_tokens", 0)
            r["output"] += data.get("output_tokens", 0)
            if not complete:
                r["partial"] += 1
                continue
            r["measured"] += 1
            # Compare only explicit disabled runs vs successful insertions.
            # An empty selection or hardware failure isn't a control group.
            if (
                not t.get("root")
                or not t.get("base_revision")
                or a.get("assigned_base") != t["base_revision"]
                or (not selected and info["mode"] != "DISABLED")
                or (selected and info["mode"] not in {"TEXT", "NPU", "CACHE"})
                or len(attempts) != 1
                or not a.get("end")
                or a.get("failed") is not False
                or t.get("status") not in {"APPLIED", "COMPLETED"}
                or t.get("cleaned")
            ):
                continue
            outcome = supervision.outcome(t)
            accepted, _ = lab_metrics.verified_outcome(t, a["provider"])
            if accepted is None:
                continue
            if outcome in (-1, 1):
                r["verified" if outcome == 1 else "rejected"] += 1
            model = lab_metrics.group(t, a, False)[1]
            if (
                not accepted
                or outcome != 1
                or type(outcome) is not int
                or model == "UNKNOWN"
                or conflict(a)
            ):
                continue
            key = (
                t["project"],
                t.get("root"),
                a["assigned_base"],
                a.get("profile_version"),
                a["provider"],
                model,
                t.get("category"),
                t.get("role"),
                t.get("kind"),
                t.get("complexity"),
                t.get("risk"),
                t.get("mode"),
                bool(t.get("static_read")),
                len(t.get("paths", [])),
            )
            env = attempt_environment.key(a)
            if not env:
                if not attempt_environment.legacy(a):
                    uncertain.add(key)
                continue
            groups[(*key, env)][int(selected)].append(
                data["input_tokens"] + data["output_tokens"]
            )
    for group, (off, on) in groups.items():
        if group[:-1] not in uncertain and min(len(off), len(on)) >= 3:
            r = stats[group[0]]
            r["matched"] += len(on)
            r["actual"] += sum(on)
            r["baseline"] += round(median(off) * len(on))
    return list(stats.values())

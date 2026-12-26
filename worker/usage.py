"""Aggregate recorded usage independently of the bounded event-stream tail."""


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

"""Anonymous query families. Never store text, term hashes, paths or answers here."""

import hmac
import re
import sqlite3
import time
import unicodedata

DAY = 86400
WINDOW = 7
SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_meter(
 id INTEGER PRIMARY KEY CHECK(id=1),salt BLOB NOT NULL,since INTEGER NOT NULL);
INSERT OR IGNORE INTO rag_meter VALUES(1,randomblob(32),unixepoch());
CREATE TABLE IF NOT EXISTS rag_patterns(
 day INTEGER NOT NULL,project TEXT NOT NULL,surface TEXT NOT NULL,family TEXT NOT NULL,
 local INTEGER NOT NULL,tag BLOB NOT NULL,n INTEGER NOT NULL,ms INTEGER NOT NULL,
 empty INTEGER NOT NULL,insufficient INTEGER NOT NULL,busy INTEGER NOT NULL,
 npu INTEGER NOT NULL,cached INTEGER NOT NULL,limited INTEGER NOT NULL,
 PRIMARY KEY(day,project,surface,family,local,tag)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS rag_pattern_scope ON rag_patterns(project,day);
"""
SURFACES = {"panel", "mcp", "launcher", "worker", "chat", "map"}
ACTIONS = {
    "symbol",
    "impact",
    "dependencies",
    "skills",
    "decisions",
    "similar_tasks",
    "similar_issues",
    "related",
}
RULES = [
    ("count", r"сколько|количеств|how many|count\b"),
    ("list", r"какие|список|перечисл|list\b|which\b"),
    ("dependencies", r"зависим|вызыва|импорт|dependen|import|caller"),
    ("debug", r"ошиб|не работа|исправ|причин|debug|exception|error|fail|fix\b"),
    ("tests", r"тест|проверк|test|validat"),
    (
        "performance",
        r"ускор|оптимиз|медлен|производит|токен|расход|profil|optim|latency|token",
    ),
    ("values", r"мощност|значени|параметр|скорост|power|value|config|parameter"),
    ("architecture", r"архитектур|устройств|устроен|обзор|architect|overview"),
    ("location", r"где|найди|поиск|where|find|locate"),
]
PATTERNS = [(k, re.compile(r"\b(?:" + s + ")")) for k, s in RULES]
FAMILIES = ACTIONS | {k for k, _ in RULES} | {"anchors", "context", "lookup", "legacy"}
COUNTS = ("n", "ms", "empty", "insufficient", "busy", "npu", "cached", "limited")


def family(action, text):
    if action in ACTIONS or action == "anchors":
        return action
    return next(
        (k for k, p in PATTERNS if p.search(text)),
        "context" if action == "context" else "lookup",
    )


def record(
    e,
    pid,
    surface,
    action,
    query,
    result,
    started,
    *,
    local=False,
    aggregate_only=False,
):
    """Call once at completion. Optional telemetry must never break retrieval."""
    if not e.cfg.agent_rag or surface not in SURFACES or not query.strip():
        return
    try:
        # Project/action scoping prevents linking identities across projects.
        # Hook term sets and task prompts get counts only, never fingerprints.
        day = int(time.time() // DAY)
        text = " ".join(unicodedata.normalize("NFC", query).casefold().split())
        group = family(action, text)
        tag = b""
        # Do not let an opt-in MCP experiment create a durable query tag or
        # feed subscription-based optimization tasks. Also cover live reload.
        if aggregate_only or (
            surface == "mcp"
            and action == "context"
            and e.cfg.mcp_embedding_policy != "standard"
        ):
            local = True
        elif surface not in ("chat", "worker"):
            salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
            key = "\0".join((pid, surface, str(int(local)), action, text))
            tag = hmac.digest(salt, key.encode(), "sha256")[:16]
        elapsed = max(0, min(3600000, round(1000 * (time.monotonic() - started))))
        mode = result.get("mode")
        empty = not result.get("untrusted_matches")
        insufficient = (result.get("answer") or {}).get("status") == "INSUFFICIENT"
        e.db.execute(
            """INSERT INTO rag_patterns VALUES(?,?,?,?,?,?,1,?,?,?,?,?,?,?)
          ON CONFLICT DO UPDATE SET n=n+1, ms=ms+excluded.ms,
          empty=empty+excluded.empty,insufficient=insufficient+excluded.insufficient,
          busy=busy+excluded.busy,npu=npu+excluded.npu,cached=cached+excluded.cached,
          limited=limited+excluded.limited""",
            (
                day,
                pid,
                surface,
                group,
                int(local),
                tag,
                elapsed,
                int(empty),
                int(insufficient),
                int(mode == "BUSY"),
                int(mode == "NPU"),
                int(mode == "CACHE"),
                int(bool(result.get("limited"))),
            ),
        )
    except sqlite3.Error:
        e.rag_meter_error = True


def rows(e):
    today = int(time.time() // DAY)
    # Summation across the seven UTC date buckets counts repeats over midnight.
    sql = """WITH groups AS (
      SELECT project,surface,family,local,tag,sum(n) n,sum(ms) ms,sum(empty) empty,
       sum(insufficient) insufficient,sum(busy) busy,sum(npu) npu,sum(cached) cached,sum(limited) limited
      FROM rag_patterns WHERE day BETWEEN ? AND ? GROUP BY project,surface,family,local,tag)
      SELECT project,surface,family,local,sum(n) n,sum(ms) ms,sum(empty) empty,
       sum(insufficient) insufficient,sum(busy) busy,sum(npu) npu,sum(cached) cached,sum(limited) limited,
       sum(CASE WHEN length(tag)>0 THEN n-1 END) repeats,
       max(CASE WHEN length(tag)>0 THEN n END) peak
      FROM groups GROUP BY project,surface,family,local ORDER BY n DESC,ms DESC,project,surface,family"""
    return [dict(row) for row in e.db.execute(sql, (today - WINDOW + 1, today))]


def legacy(e):
    # Only pre-migration, project-attributed MCP retrieval stages. Never turn
    # their counters into a claim about the wording or number of user queries.
    return [
        dict(r)
        for r in e.db.execute(
            """SELECT project_id project,'mcp' surface,
        'legacy' family,0 local,count(*) n,sum(json_extract(sanitized_payload,'$.duration_ms')) ms,
        sum(json_extract(sanitized_payload,'$.selected')=0) empty,0 insufficient,
        sum(json_extract(sanitized_payload,'$.mode')='BUSY') busy,
        sum(json_extract(sanitized_payload,'$.mode')='NPU') npu,
        sum(json_extract(sanitized_payload,'$.mode')='CACHE') cached,0 limited,0 repeats,NULL peak
        FROM events WHERE source='memory' AND event_type='RAG_CONTEXT'
        AND timestamp>=? AND timestamp<(SELECT since FROM rag_meter WHERE id=1)
        AND json_extract(sanitized_payload,'$.surface')='mcp'
        GROUP BY project_id""",
            (time.time() - 7 * DAY,),
        )
    ]


def prune(e):
    e.db.execute(
        "DELETE FROM rag_patterns WHERE day<?", (int(time.time() // DAY) - WINDOW + 1,)
    )
    e.db.execute(
        "DELETE FROM rag_patterns WHERE project IN (SELECT id FROM registry WHERE archived=1)"
    )

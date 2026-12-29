"""Bounded descending scans for the two private replay ledgers."""

# Only module constants form SQL. The project, positions, watermark and
# page size are always parameters. See replay_events and replay_lab.
EVENTS = ("events", "project_id", "timestamp", "event_id")
LAB = ("lab_history", "scope", "at", "seq")
MAX_KEY = 2**63 - 1
# Exclusive sentinel. Only its predecessor may be bound to a SQLite statement.
PAST_END = MAX_KEY + 1

# Cost gates only. The SQL result must be identical for either query plan.
MAX_PREFIX = 2048
MIN_GROWTH = 8192
PROBE = 128


def _small_snapshot(db, ledger, scope, before, high):
    """Only consider a rowid scan when a large late burst obscures a short prefix."""
    table, scope_col, clock, key = ledger
    # Endpoint seeks on the integer primary key. Use the actual lower bound
    # since a high sequence can survive retention or a restored database.
    oldest, newest = db.execute(
        f"SELECT (SELECT min({key}) FROM {table}), (SELECT max({key}) FROM {table})"
    ).fetchone()
    if oldest is None or high - oldest >= MAX_PREFIX or newest - high < MIN_GROWTH:
        return False
    # A busy unrelated project must not trigger sorting a quiet project's rows.
    # Stop on the first old ID (the common case after one large tie).
    head = f"""SELECT {key} FROM {table} WHERE {scope_col}=? AND {clock}<?
        ORDER BY {clock} DESC,{key} DESC"""
    old = db.execute(
        f"SELECT 1 FROM ({head} LIMIT ?) WHERE {key}<=? LIMIT 1",
        (scope, before, PROBE, high),
    ).fetchone()
    return (
        not old
        and db.execute(
            f"{head} LIMIT 1 OFFSET ?", (scope, before, PROBE - 1)
        ).fetchone()
        is not None
    )


def rows(db, ledger, projection, params, scope, before, exclusive, limit, high):
    """Seek within a tie first, then scan older times below the original watermark.

    SQLite can scan an entire tie on each page with a tuple comparison.
    A fixed time and an explicit ID bound use all three index columns.
    A late burst immediately below the cursor can also be one large tie.
    Skip its new prefix with a second seek, without a query per timestamp.
    """
    table, scope_col, clock, key = ledger
    where = f"FROM {table} AS h WHERE {scope_col}=? AND {clock}"
    order = f" ORDER BY {clock} DESC,{key} DESC LIMIT ?"
    base = f"SELECT {projection} {where}"
    tied = base + f"=? AND {key}<=?" + order
    older = base + f"<? AND {key}<=?" + order
    cap = min(exclusive - 1, high)
    if cap > 0:
        for row in db.execute(tied, (*params, scope, before, cap, limit)):
            yield row
            limit -= 1
        if not limit:
            return

    if high < MAX_KEY:
        top = db.execute(
            f"SELECT {clock},{key} {where}<?{order}", (scope, before, 1)
        ).fetchone()
        if not top:
            return
        if top[1] > high:
            before = top[0]
            for row in db.execute(tied, (*params, scope, before, high, limit)):
                yield row
                limit -= 1
            if not limit:
                return
            if _small_snapshot(db, ledger, scope, before, high):
                # Sort only keys and timestamps in the short frozen prefix.
                # Materialize before the correlated lab permission projection.
                yield from db.execute(
                    f"""WITH chosen AS MATERIALIZED (
                        SELECT {key} FROM {table} NOT INDEXED
                        WHERE {scope_col}=? AND {clock}<? AND {key}<=? {order}
                    )
                    SELECT {projection} FROM {table} AS h NOT INDEXED
                    WHERE {scope_col}=? AND {key} IN (SELECT {key} FROM chosen)
                    ORDER BY {clock} DESC,{key} DESC""",
                    (scope, before, high, limit, *params, scope),
                )
                return
    yield from db.execute(older, (*params, scope, before, high, limit))

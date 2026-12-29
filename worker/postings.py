"""Rebuildable inverted index over project-scoped term hashes, never source text."""

import re
import sqlite3

# No changes to the authoritative rag_units layout. SQLite maintains rowids for
# this indexed table. A query always re-joins the authorized project snapshot.
CREATE = """
CREATE VIRTUAL TABLE rag_postings USING fts5(terms,content='',detail=none,
    tokenize='ascii',contentless_delete=1);
INSERT INTO rag_postings(rowid,terms) SELECT rowid,'p'||hex(project)||' '||keywords FROM rag_units;
CREATE TRIGGER rag_terms_insert AFTER INSERT ON rag_units BEGIN
 INSERT OR REPLACE INTO rag_postings(rowid,terms) VALUES(new.rowid,'p'||hex(new.project)||' '||new.keywords);
END;
CREATE TRIGGER rag_terms_delete AFTER DELETE ON rag_units BEGIN
 DELETE FROM rag_postings WHERE rowid=old.rowid;
END;
CREATE TRIGGER rag_terms_update AFTER UPDATE OF project,keywords,rowid ON rag_units BEGIN
 DELETE FROM rag_postings WHERE rowid=old.rowid;
 INSERT INTO rag_postings(rowid,terms) VALUES(new.rowid,'p'||hex(new.project)||' '||new.keywords);
END;
"""


def available(db):
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag_postings'"
        ).fetchone()
    )


def initialize(db):
    if (
        available(db)
        or sqlite3.sqlite_version_info < (3, 43)
        or not db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[
            0
        ]
    ):
        return
    try:
        db.executescript("BEGIN IMMEDIATE;" + CREATE + "COMMIT;")
    except sqlite3.Error:
        db.rollback()
        # The original JSON matcher is valid while a new index is unavailable.
        if not available(db):
            return


def match(db, pid, terms):
    if (
        not terms
        or not all(re.fullmatch("[0-9a-f]{16}", t) for t in terms)
        or not available(db)
    ):
        return None
    return "p" + pid.encode().hex() + " AND (" + " OR ".join(sorted(terms)) + ")"

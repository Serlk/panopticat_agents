"""Bounded lookups of operator history boundaries. Never grant a live job alias."""

from . import file_view
from .policy import require


def latest(e, pid):
    row = e.db.execute(
        """SELECT event_id,event_type FROM events WHERE project_id=? AND task_id IS NULL
        AND event_type IN ('PROJECT_REGISTERED','PROJECT_RENAMED')
        ORDER BY event_id DESC LIMIT 1""",
        (pid,),
    ).fetchone()
    return row[0] if row and row[1] == "PROJECT_RENAMED" else None


def boundary(e, pid, after):
    # Events move to the current ID in the registry transaction. Only the
    # very next boundary proves the spelling immediately before it. This
    # index lookup is independent of historical profile time and pagination.
    row = e.db.execute(
        """SELECT event_id,event_type,source,schema_version,sanitized_payload
        FROM events WHERE project_id=? AND event_id>? AND task_id IS NULL
        AND event_type IN ('PROJECT_REGISTERED','PROJECT_RENAMED')
        ORDER BY event_id LIMIT 1""",
        (pid, after),
    ).fetchone()
    if not row:
        return pid, None
    return _rename(row)


def _rename(row):
    from . import lab_replay

    mark = lab_replay.payload_json(row["sanitized_payload"]).get("replay")
    require(
        row["event_type"] == "PROJECT_RENAMED"
        and row["source"] == "worker"
        and row["schema_version"] == 1
        and isinstance(mark, dict)
        and isinstance(mark.get("previous"), str)
        and file_view.PROJECT_ID.fullmatch(mark["previous"]),
        "unknown registration boundary",
    )
    return mark["previous"], row["event_id"]


def registration(e, pid, first, watermark):
    # The proof names the original assignment. Its read reference also
    # expires on a later rename, even if the spelling returns to pid.
    if not first:
        return None
    latest = e.db.execute(
        """SELECT event_id,event_type,source,schema_version,sanitized_payload
        FROM events WHERE project_id=? AND event_id>=? AND task_id IS NULL
        AND event_type IN ('PROJECT_REGISTERED','PROJECT_RENAMED')
        ORDER BY event_id DESC LIMIT 1""",
        (pid, first),
    ).fetchone()
    require(latest and latest["event_id"] <= watermark, "registration changed")
    return [first, _rename(latest)[1]]

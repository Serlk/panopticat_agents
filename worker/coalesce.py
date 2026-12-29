"""Conservative coalescing for identical, immutable static reads from one chat."""

import hashlib
import json

from . import routing, trees
from .admin import identity


def fingerprint(e, job, chat_ref, project, profile, base, branch, mode):
    if not (
        job.static_read
        and chat_ref
        and job.request_id
        and not job.depends_on
        and job.expected_revision == base
    ):
        return None
    fields = job.request_fields()
    fields.pop("request_id", None)
    return hashlib.sha256(
        trees.pack(
            [
                "static-v1",
                chat_ref,
                fields,
                base,
                branch,
                mode,
                identity(project.root),
                profile,
                e.cfg.model_dump(mode="json"),
            ]
        )
    ).hexdigest()


def active(e, key, pid):
    if key is None:
        return
    for row in e.db.execute(
        """SELECT body FROM jobs WHERE project=? AND json_extract(body,'$.read_equivalence')=?
        AND json_extract(body,'$.status') IN ('QUEUED','RUNNING')""",
        (pid, key),
    ):
        t = json.loads(row[0])
        if (
            t.get("shared_scope")
            and t.get("static_read")
            and not t.get("feedback")
            and not t.get("iterations")
            and len(t["attempts"]) <= 1
            and not routing.changed(e, t)
            and not e.db.execute(
                "SELECT 1 FROM signals WHERE id=?", (t["task_id"],)
            ).fetchone()
            and (t["owner"] == "unassigned" or e.providers.data_allowed(t, t["owner"]))
        ):
            return t

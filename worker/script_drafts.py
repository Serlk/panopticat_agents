"""One text proposal in private task storage. No executable, shell or project write."""

import json
import re
import shlex

from pydantic import Field

from . import strata_access, trees
from .policy import Strict, require

NAME = r"^[A-Za-z][A-Za-z0-9_-]{0,62}\.(?:py|sh|ps1)$"
LIMIT = 8192


class Draft(Strict):
    summary: str = Field(min_length=1, max_length=800)
    script: str = Field(min_length=1, max_length=LIMIT)


def valid(t):
    return (
        t.get("provider") == "strata"
        and t.get("local_only")
        and t.get("kind") == "task"
        and t.get("role") == "researcher"
        and t.get("mode") == "SAFE"
        and t.get("risk") == "normal"
        and t.get("complexity") == "small"
        and re.fullmatch(NAME, t.get("script_name") or "") is not None
    )


def prompt(t, root, previous, bound):
    require(valid(t), "invalid proposal")
    refs = {}
    if t["paths"]:
        index = strata_access.index(root, t["base_revision"], t["paths"])
        require(set(index) == set(t["paths"]), "static scope mismatch")
        for path in index:
            files, _ = strata_access.materialize(
                root, index, "head -c 4096 -- " + shlex.quote(path), bound
            )
            data = trees.raw(files[path])
            require(len(data) <= 4096, "unsupported static file")
            refs[path] = data.decode("utf8")
    name = t["script_name"]
    return json.dumps(
        {
            "name": name,
            "task": t["task"],
            "criteria": t["criteria"],
            "plan": t.get("plan"),
            "feedback": t.get("feedback"),
            "references": refs,
            "previous": trees.raw(previous[name]).decode() if previous else None,
        },
        ensure_ascii=False,
    )


def candidate(t, result):
    require(
        valid(t)
        and t["phase"] == "task"
        and t.get("plan_review")
        and t["owner"] == "strata",
        "invalid proposal",
    )
    text = result.get("script")
    require(
        isinstance(text, str)
        and text.strip()
        and not text.strip().startswith("```")
        and all(c.isprintable() or c in "\t\r\n" for c in text)
        and len(text.encode()) <= LIMIT,
        "invalid proposal",
    )
    return {t["script_name"]: trees.encode(text.encode())}

"""Private project vocabulary for typed, versioned collections. No executable selectors."""

import hashlib
import os
import re
from itertools import zip_longest
from typing import Annotated

from pydantic import Field

from . import file_view, retrieval
from . import memory_sources as sources
from .policy import Strict, require

Label = Annotated[str, Field(pattern=r"^[\w .-]{1,48}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Group(Strict):
    label: Label
    aliases: list[Label] = Field(min_length=1, max_length=24)
    file: str
    key: str = ""
    width: int | None = Field(default=None, ge=1, le=128)
    title: str | int | None = None
    # A change in the data or in the meaning of a tuple invalidates the mapping.
    pins: dict[str, Digest] = Field(min_length=1, max_length=4)


class Catalog(Strict):
    project: str
    root: list[int]
    version: int
    groups: list[Group] = Field(min_length=1, max_length=32)


def load(folder, root, project):
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", project), "invalid project")
    path = folder / "local-memory" / (project + ".catalogs.json")
    if not os.path.lexists(path):
        return [], ""
    manifest, stamp = sources.private_manifest(path, root, project)
    return Catalog.model_validate(manifest, strict=True).groups, stamp


def read(folder, git, project, exclude, game, rev, parsed):
    from .memory import item, safe

    groups, stamp = load(folder, git.repo.root, project)
    selected = [
        group
        for group in groups
        if any(
            len(retrieval.WORDS.findall(alias)) == len(parsed.groups)
            and retrieval.covers(parsed, alias)
            for alias in group.aliases
        )
    ]
    if not selected:
        return [], stamp
    require(len(selected) <= 8, "too many groups")
    wanted = {name for group in selected for name in group.pins}
    files = {
        name: (oid, size)
        for name, oid, size in file_view.entries(git, exclude, game, rev)
        if name in wanted and 0 < size <= file_view.PREVIEW
    }
    require(
        files.keys() == wanted and sum(n for _, n in files.values()) <= 262144,
        "missing input",
    )
    content = {}
    for name, (oid, size) in files.items():
        blob = git.git("cat-file", "blob", oid, limit=size + 32)
        preview = file_view.text_preview(blob, rev)
        require(preview["status"] == "TEXT", "unavailable input")
        content[name] = (hashlib.sha256(blob).hexdigest(), preview["content"])
    batches = []
    seen = set()
    for group in selected:
        require(
            group.file.endswith(".json")
            and group.file in group.pins
            and safe(group.label)
            and all(content[name][0] == digest for name, digest in group.pins.items()),
            "stale catalog",
        )
        text = content[group.file][1]
        obj = sources.structured(".json", text)
        records = obj[group.key] if group.key else obj
        require(
            isinstance(records, dict) and 1 <= len(records) <= 512, "invalid catalog"
        )
        lines = text.splitlines()
        spans = retrieval.locations(
            ".json", lines, obj if group.key else None, group.key, records
        )
        batch = []
        for (identity, record), (line, end) in zip(records.items(), spans, strict=True):
            if group.width is not None:
                require(isinstance(record, list), "invalid tuple")
                if len(record) != group.width:
                    continue
            else:
                require(isinstance(record, dict), "invalid entry")
            key = (group.file, group.key, identity)
            require(key not in seen, "overlap")
            seen.add(key)
            name = identity if group.title is None else record[group.title]
            require(
                isinstance(name, str)
                and 0 < len(name) <= 128
                and safe(name)
                and name in "\n".join(lines[line - 1 : end]),
                "invalid name",
            )
            batch.append(
                item(
                    "doc",
                    name + " · " + group.label,
                    path=group.file,
                    line=line,
                    end_line=end,
                    listing=True,
                    _label=key,
                    _group=group.label,
                )
            )
        require(batch, "empty group")
        batches.append(batch)
    return [r for pair in zip_longest(*batches) for r in pair if r], stamp

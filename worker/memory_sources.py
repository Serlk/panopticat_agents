"""Bounded structured evidence and exact owner-pinned local documents."""

import csv
import hashlib
import io
import json
import os
import re
import stat
import tomllib
from pathlib import PurePosixPath

import yaml

from . import file_view, git_safe, retrieval
from .memory_terms import terms
from .policy import require

FORMATS = {".json", ".yaml", ".yml", ".toml", ".csv", ".tsv"}
PRIVATE = re.compile(
    r"(?i)(?:password|passwd|secret|credential|token|private.?key|api.?key|authorization|парол|токен|bearer\s|://[^\s/]+@)"
)
DRIVE = re.compile(
    r"(?i)\b(?:двигател\w*|мотор\w*|тяга|тяги|привод\w*|бензин\w*|дизел\w*|engine|traction|motor|powertrain)\b"
)
PAIR = re.compile(r"(?i)\b(?:об[ае]|обоих|обеих|обоим|обеим|both)\b")
RELATION = re.compile(
    r"(?i)\b(?:двигател\w*|мотор\w*|привод\w*|тяга|engine|motor|powertrain)\b"
)
FIELD = re.compile(r"(?i)(?:id|[a-z]{1,48}_id|ref|engine|motor|drive|base|parent|uses)")
ABSENT = re.compile(
    r"(?i)^(?:без (?:тяги|мотора|двигателя)|нет|отсутствует|none|no engine|[-—–]+|n/a)(?:[., ]|$)"
)


def pairs(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate key")
    return result


def structured(suffix, text):
    """Parse bounded data. Never resolve a reference, include, alias, or custom tag."""
    require(not PRIVATE.search(text), "sensitive document")
    if suffix in (".yaml", ".yml"):
        depth = 0
        for i, event in enumerate(yaml.parse(text, Loader=yaml.BaseLoader)):
            require(
                i < 4096
                and not getattr(event, "anchor", None)
                and not getattr(event, "tag", None),
                "unsafe YAML",
            )
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
                require(depth <= 16, "deep YAML")
            if isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1

        class Strings(yaml.BaseLoader):
            def construct_mapping(self, node, deep=False):
                return pairs(
                    [
                        (
                            self.construct_object(k, deep=True),
                            self.construct_object(v, deep=True),
                        )
                        for k, v in node.value
                    ]
                )

        value = yaml.load(text, Loader=Strings)
    elif suffix == ".json":
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=reject)
    elif suffix == ".toml":
        value = tomllib.loads(text)
    else:
        value = list(
            csv.reader(
                io.StringIO(text),
                delimiter="," if suffix == ".csv" else "\t",
                strict=True,
            )
        )
    count = 0

    def validate(v, depth):
        nonlocal count
        count += 1
        require(count <= 4096 and depth <= 16, "oversized document")
        if isinstance(v, dict):
            for k, child in v.items():
                require(isinstance(k, str) and not PRIVATE.search(k), "invalid key")
                validate(child, depth + 1)
        elif isinstance(v, list):
            for child in v:
                validate(child, depth + 1)
        elif isinstance(v, str):
            require(not PRIVATE.search(v), "sensitive value")

    validate(value, 0)
    return value


def reject(_):
    raise ValueError("invalid number")


def parse_document(suffix, text):
    try:
        obj = structured(suffix, text)
        # Bind only parsed, top-level scalar fields. Quotes, comments and
        # nested objects cannot manufacture relationships by imitating keys.
        if not isinstance(obj, dict):
            return obj, {}
        result = {
            key: v
            for key, v in obj.items()
            if FIELD.fullmatch(key)
            and isinstance(v, str)
            and re.fullmatch(r"[\w.-]{2,64}", v)
        }
        return obj, result if len(result) <= 32 else {}
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        csv.Error,
        yaml.YAMLError,
    ):
        return None


def focus(query):
    # For "both <entities>" the class of objects matters more than a generic property.
    if not PAIR.search(query):
        return ()
    content = RELATION.sub(" ", PAIR.sub(" ", query))
    content = re.sub(
        r"(?i)\b(?:использу\w*|работа\w*|име\w*|стои\w*|установ\w*|use[sd]?|have|which|do|on|на|для)\b",
        " ",
        content,
    )
    return tuple(g for g in terms(content).groups if len(g[0]) >= 3)


def mentions(groups, text):
    words = re.findall(r"\w+", text.casefold())
    return any(w.startswith(group) for group in groups for w in words)


def table(name, lines, query):
    """Extract evidence from real rows under a matching document or section title."""
    from .memory import item, safe

    parsed = terms(query)
    groups = focus(query) or parsed.groups
    if not groups or parsed.metric:
        return []
    title = section = ""
    header = []
    fence = ""
    confirmed = False
    rows = []
    for n, line in enumerate(lines, 1):
        raw = line.strip()
        if fence:
            if re.fullmatch(fence[0] + "{" + str(len(fence)) + ",}", raw):
                fence = ""
            continue
        if marker := re.match(r"`{3,}|~{3,}", raw):
            fence = marker[0]
            header = []
            continue
        if line.startswith("# "):
            title = line[:180]
        if line.startswith("#"):
            section = line[:180]
        if not raw.startswith("|") or "\\|" in raw:
            header = []
            continue
        cells = [c.strip() for c in raw.strip("|").split("|")]
        if not header:
            header = cells
            table_id = n
            confirmed = False
            continue
        if not confirmed:
            confirmed = len(cells) == len(header) and all(
                re.fullmatch(r":?-{3,}:?", c) for c in cells
            )
            if not confirmed:
                header = []
            continue
        if (
            len(cells) != len(header)
            or not cells[0]
            or re.fullmatch(r"[: -]+", cells[0])
        ):
            continue
        context = title + " " + section + " " + cells[0]
        if not mentions(groups, context):
            continue
        drive = RELATION.search(query)
        columns = [
            i
            for i, h in enumerate(header)
            if i and (DRIVE.search(h) if drive else parsed.coverage(h))
        ]
        for i in columns[:1]:
            if (
                not cells[i]
                or ABSENT.search(cells[i])
                or (
                    drive
                    and not DRIVE.search(cells[i])
                    and (
                        not RELATION.search(header[i]) or header[i].casefold() == "тяга"
                    )
                )
            ):
                continue
            text = f"{cells[0]} · {header[i]} — {cells[i]}"
            if len(text) <= 220 and safe(text) and safe(raw):
                rows.append(
                    item(
                        "doc",
                        text,
                        path=name,
                        line=n,
                        end_line=n,
                        table_row=True,
                        table_id=table_id,
                        excerpt=raw,
                    )
                )
        if len(rows) >= 8:
            break
    return rows


def links(rows, query):
    """Join explicit scalar references to unambiguous definitions, never to filenames."""
    ids = {}
    roots = []
    query_terms = terms(query)
    for row in rows:
        path = row.get("path", "")
        for key, value in row.pop("_relations", {}).items():
            if key.casefold() == "id":
                ids.setdefault(value, {}).setdefault(path, row)
            elif query_terms.coverage(row["text"]):
                roots.append((row, value))
    for row, value in roots:
        matches = ids.get(value, {})
        if len(matches) == 1 and row["path"] not in matches:
            row["linked"] = next(iter(matches.values()))["linked"] = True


def bind(rows, fields):
    for key, value in fields.items():
        pattern = re.compile(
            r'(?<![\w.-])["\']?'
            + re.escape(key)
            + r'["\']?\s*[:=]\s*["\']?'
            + re.escape(value)
            + r"(?![\w.-])"
        )
        for row in rows:
            if pattern.search(row["text"]):
                row.setdefault("_relations", {})[key] = value
                break


def private_manifest(location, root, project):
    private = location.parent.lstat()
    require(
        stat.S_ISDIR(private.st_mode)
        and private.st_uid == os.getuid()
        and stat.S_IMODE(private.st_mode) == 0o700,
        "private directory required",
    )
    with os.fdopen(git_safe.open_path(location), "rb") as f:
        st = os.fstat(f.fileno())
        require(
            st.st_uid == os.getuid()
            and st.st_nlink == 1
            and stat.S_IMODE(st.st_mode) == 0o600,
            "private manifest required",
        )
        raw = f.read(8193)
        require(len(raw) <= 8192, "large manifest")
        manifest = json.loads(raw, object_pairs_hook=pairs)
    info = root.stat()
    require(
        type(manifest["version"]) is int
        and manifest["version"] == 1
        and manifest["project"] == project
        and manifest["root"] == [info.st_dev, info.st_ino],
        "wrong root",
    )
    return manifest, hashlib.sha256(raw).hexdigest()


def pinned(folder, root, project, exclude, game, query):
    """Only exact private, owner-selected revisions, outside projects and workspaces."""
    from .memory import describe, safe, working_file

    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", project), "invalid project")
    location = folder / "local-memory" / (project + ".json")
    if not os.path.lexists(location):
        return [], "", False
    try:
        manifest, stamp = private_manifest(location, root, project)
        files = manifest["files"]
        require(type(files) is dict and 1 <= len(files) <= 12, "invalid sources")
        rows = []
        for path, sha in files.items():
            p = PurePosixPath(path)
            require(
                p.suffix.lower() in {".md", ".rst", ".txt"}
                and not p.is_absolute()
                and p.as_posix() == path
                and len(path) <= 220
                and safe(path)
                and not any(part.startswith(".") for part in p.parts)
                and file_view.permitted(path, exclude, game),
                "unavailable source",
            )
            require(
                not any(
                    os.path.lexists(root / part / ".git")
                    for part in p.parents
                    if part.parts
                ),
                "nested repository",
            )
            blob = working_file(root, path, file_view.PREVIEW)
            require(hashlib.sha256(blob).hexdigest() == sha, "local file changed")
            parsed = terms(query)
            for row in describe(path, blob, "", query):
                if (
                    row.get("listing")
                    or row.get("table_row")
                    or (
                        not PAIR.search(query)
                        and (not parsed.metric or "power" in row or "quantity" in row)
                        and (
                            retrieval.covers(parsed, row["text"])
                            if parsed.inventory
                            else parsed.coverage(
                                row.get("section", "") + " " + row["text"]
                            )
                            >= max(1, min(2, len(parsed.groups)))
                        )
                    )
                ):
                    row.update(
                        local_digest=sha, excerpt=row.get("excerpt", row["text"])
                    )
                    rows.append(row)
        return rows, stamp, False
    except (ValueError, OSError, TypeError, KeyError, RecursionError):
        return [], "", True

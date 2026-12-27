"""Question evidence and bounded inventories. Never access files or run a model."""

import csv
import re
import tomllib
from dataclasses import replace
from pathlib import PurePosixPath

import yaml

from .memory_terms import ENDINGS, WORDS

IDENTITY = re.compile(
    r"имя|название|наименование|объект|элемент|вариант|название модели|name|title|item|variant|identifier|id",
    re.IGNORECASE,
)
STATUS = re.compile(
    r"статус|состояние|этап|готовность|доступность|status|stage|state|availability",
    re.IGNORECASE,
)
OTHER = re.compile(
    r"значение|описание|параметр|свойство|характеристика|атрибут|ключ|value|description|property|attribute|parameter|key|setting",
    re.IGNORECASE,
)
NOISE = re.compile(
    r"(?:^|/)(?:locales?|i18n|translations?|l10n|changelog|vendor)(?:/|\.)",
    re.IGNORECASE,
)
FORMAT = re.compile(r"^\s*(?:[-*+] |\d+[.)] )(.+)")
SCOPE = re.compile(
    r"\b(?:архив\w*|план\w*|удал[её]н\w*|устаревш\w*|пример\w*|будущ\w*|deprecated|planned|removed|archive\w*|examples?)\b",
    re.IGNORECASE,
)


def roots(text):
    """Match whole inflected words, not substrings in unrelated names."""
    for word in WORDS.findall(text.casefold().replace("ё", "е")):
        yield word
        yield ENDINGS.sub("", word)
        if len(word) > 4 and word.endswith("s") and word.isascii():
            yield word[:-1]


def coverage(parsed, text):
    if not parsed.groups:
        return 0
    tokens = set(roots(text))
    return sum(
        any(t in tokens for word in group for t in roots(word))
        for group in parsed.groups
    )


def covers(parsed, text):
    return bool(parsed.groups) and coverage(parsed, text) == len(parsed.groups)


def columns(header, parsed, section):
    """Require a matching class in this section or its identifying column."""
    explicit = next(
        (
            i
            for i, h in enumerate(header)
            if len(WORDS.findall(h)) == len(parsed.groups) and covers(parsed, h)
        ),
        None,
    )
    named = next((i for i, h in enumerate(header) if IDENTITY.fullmatch(h)), None)
    if named is not None and covers(parsed, section):
        key = named
    elif explicit is not None:
        key = explicit
    elif not covers(parsed, section):
        return None
    else:
        key = 1 if header[0] in ("№", "#", "N", "No.") and len(header) > 1 else 0
        if OTHER.fullmatch(header[key]) or STATUS.fullmatch(header[key]):
            return None
    return key, next(
        (i for i, h in enumerate(header) if STATUS.fullmatch(h) and i != key), None
    )


def sections(rows, lines):
    """Attach the nearest safe heading to retrieval, not to the quoted text."""
    from .memory import safe

    by_line = {}
    for row in rows:
        by_line.setdefault(row["line"], []).append(row)
    title = ""
    fence = ""
    for n, line in enumerate(lines, 1):
        raw = line.strip()
        if fence:
            if re.fullmatch(fence[0] + "{" + str(len(fence)) + ",}", raw):
                fence = ""
            continue
        if marker := re.match(r"`{3,}|~{3,}", raw):
            fence = marker[0]
            continue
        if heading := re.match(r"^#{1,6}\s+(.+)", raw):
            title = heading[1][:96] if safe(raw) else ""
            continue
        if title:
            for row in by_line.get(n, ()):
                row["section"] = title


def locations(suffix, lines, obj, key, items):
    """Match the parsed sequence by key and index. Never guess a line by substring."""
    if suffix == ".toml":
        # tomllib has no source marks. Only cite a complete inline array.
        for n, line in enumerate(lines, 1):
            if key not in line or "=" not in line:
                continue
            try:
                if tomllib.loads(line) == {key: items}:
                    return [(n, n)] * len(items)
            except (ValueError, RecursionError):
                continue
        return []
    # Only called after strict whole-file validation (including no YAML aliases).
    try:
        node = yaml.compose("\n".join(lines), Loader=yaml.BaseLoader)
        if isinstance(obj, dict):
            if not isinstance(node, yaml.MappingNode):
                return []
            node = next((v for k, v in node.value if k.value == key), None)
        if isinstance(items, dict) and isinstance(node, yaml.MappingNode):
            if [key.value for key, _ in node.value] != list(items):
                return []
            return [
                (k.start_mark.line + 1, v.end_mark.line + int(v.end_mark.column > 0))
                for k, v in node.value
            ]
        if not isinstance(node, yaml.SequenceNode) or len(node.value) != len(items):
            return []
        return [
            (v.start_mark.line + 1, v.end_mark.line + int(v.end_mark.column > 0))
            for v in node.value
        ]
    except (yaml.YAMLError, RecursionError):
        return []


def inventory(name, lines, parsed, obj=None):
    """Use actual table cells or list lines. Titles supply scope, never items."""
    from .memory import item, safe

    suffix = PurePosixPath(name).suffix.casefold()
    if not parsed.inventory or not parsed.groups or NOISE.search(name):
        return []
    rows = []
    cap = 128 if parsed.count else 21
    seen = set()
    ancestors = {}
    comment = False
    section = ""
    fence = ""
    header = []
    selected = None
    confirmed = False

    def add(number, label, status="", group="", end=None):
        if (
            not label
            or len(label) > 180
            or not safe(label)
            or not safe(lines[number - 1].strip().replace("\t", " "))
        ):
            return
        label = label.strip("*` ").strip()
        if not label or not WORDS.search(label):
            return
        detail = " · ".join(d for d in (status, group) if d)
        text = label + (" · " + detail if detail else "")
        key = tuple(
            " ".join(part.casefold().split()) for part in (label, status, group)
        )
        if len(text) <= 220 and safe(text) and key not in seen:
            seen.add(key)
            rows.append(
                item(
                    "doc",
                    text,
                    path=name,
                    line=number,
                    end_line=end or number,
                    listing=True,
                    _label=key,
                    excerpt=lines[number - 1][:320],
                )
            )

    if suffix in (".json", ".toml", ".yaml", ".yml"):
        # Only direct collections. Scalar key-value settings are not inventories.
        collections = (
            obj.items() if isinstance(obj, dict) else [(PurePosixPath(name).stem, obj)]
        )
        scans = 0
        for key, items in collections:
            if not isinstance(items, (list, dict)) or not covers(parsed, key):
                continue
            if isinstance(items, dict) and (
                suffix == ".toml"
                or not all(isinstance(v, dict) for v in items.values())
            ):
                continue
            scans += 1
            if scans > 4:
                if rows:
                    rows[-1]["_sampled"] = True
                break
            spans = locations(suffix, lines, obj, key, items)
            if not spans:
                continue
            records = items.items() if isinstance(items, dict) else enumerate(items)
            for (identity, record), (start, end) in zip(records, spans, strict=True):
                if len(rows) >= cap:
                    rows[-1]["_sampled"] = True
                    return rows
                if isinstance(record, str):
                    label, state = record, ""
                elif isinstance(record, dict):
                    label = next(
                        (
                            record[k]
                            for k in ("name", "title", "название", "id")
                            if k in record
                        ),
                        identity if isinstance(identity, str) else None,
                    )
                    state = next(
                        (v for k, v in record.items() if STATUS.fullmatch(k)), ""
                    )
                else:
                    continue
                if (
                    not isinstance(label, str)
                    or not label
                    or not isinstance(state, str)
                    or len(label) > 180
                ):
                    continue
                if end - start > 12 or end < start:
                    continue
                excerpt = " ".join(lines[start - 1 : end])
                if (
                    label in excerpt
                    and state in excerpt
                    and safe(" ".join(excerpt.split()))
                ):
                    add(start, label, state, key if SCOPE.search(key) else "", end=end)
        return rows
    if suffix not in {".csv", ".tsv", ".md", ".txt"}:
        return []
    if suffix in (".csv", ".tsv"):
        records = csv.reader(
            lines, delimiter="," if suffix == ".csv" else "\t", strict=True
        )
        try:
            header = [h.strip() for h in next(records, [])]
            if not header:
                return []
            selected = columns(header, parsed, PurePosixPath(name).stem)
            if selected is None:
                return []
            key, state = selected
            n = records.line_num
            for record in records:
                if records.line_num == n + 1 and len(record) == len(header):
                    add(
                        n + 1,
                        record[key].strip(),
                        record[state].strip() if state is not None else "",
                    )
                n = records.line_num
                if len(rows) >= cap:
                    rows[-1]["_sampled"] = True
                    break
        except csv.Error:
            return []
        return rows
    for n, line in enumerate(lines, 1):
        if len(rows) >= cap:
            rows[-1]["_sampled"] = True
            break
        raw = line.strip()
        if fence:
            if re.fullmatch(fence[0] + "{" + str(len(fence)) + ",}", raw):
                fence = ""
            continue
        if marker := re.match(r"`{3,}|~{3,}", raw):
            fence = marker[0]
            header = []
            continue
        if comment or "<!--" in raw:
            comment = "-->" not in raw
            header = []
            continue
        if line.startswith(("    ", "\t")) or "\\|" in raw:
            header = []
            continue
        if heading := re.match(r"^(#{1,6})\s+(.+)", raw):
            depth = len(heading[1])
            section = heading[2][:160]
            ancestors = {d: v for d, v in ancestors.items() if d < depth}
            if SCOPE.search(section):
                ancestors[depth] = section
        elif raw.endswith(":") and len(raw) <= 120 and not raw.startswith("|"):
            section = raw[:-1]
        qualifier = " · ".join(ancestors.values()) or (
            section if SCOPE.search(section) else ""
        )
        if not raw.startswith("|"):
            header = []
            if (bullet := FORMAT.match(raw)) and covers(parsed, section):
                add(n, bullet[1].strip(), group=qualifier)
            continue
        cells = [c.strip() for c in raw[1:].removesuffix("|").split("|")]
        if not header:
            header = cells
            confirmed = False
            continue
        if not confirmed:
            confirmed = len(header) == len(cells) and all(
                re.fullmatch(r":?-{3,}:?", v) for v in cells
            )
            if not confirmed:
                header = []
                continue
            selected = columns(header, parsed, section)
            continue
        if selected and len(cells) == len(header):
            key, state = selected
            add(n, cells[key], cells[state] if state is not None else "", qualifier)
    return rows


def listing_answer(rows, limit, *, count=False, partial=False):
    unique = {}
    for row in rows:
        if row.get("listing"):
            unique.setdefault(row["_label"], row)
    if not unique:
        return None
    citations = [
        {
            "path": r["path"],
            "line": r["line"],
            "end_line": r["end_line"],
            "quote": r["text"],
        }
        for r in list(unique.values())[:limit]
    ]
    answer = {"status": "LIST", "citations": citations, "more": len(unique) > limit}
    if count:
        # Count source labels, not rendered citations, statuses or search hits.
        answer["count"] = len({key[0] for key in unique})
        answer["partial"] = partial
    return answer


ACTION = re.compile(
    r"настро\w*|работа\w*|добав\w*|подключ\w*|включ\w*|пада\w*|отключ\w*|установ\w*|"
    r"ошиб\w*|запуст\w*|наход\w*|найти|дела\w*|"
    r"configure|enable|disable|install|setup|find|run|fails?|works?|error|create|start"
)


def select_evidence(rows, rank, parsed, scores):
    """A similarity score may suggest a paraphrase, but cannot prove membership."""
    if not parsed.groups:
        return [] if parsed.inventory else rank

    # A shared operation ("enable", "configure") is not a shared subject.
    focus = replace(
        parsed, groups=tuple(g for g in parsed.groups if not ACTION.fullmatch(g[0]))
    )

    def priority(i):
        row = rows[i]
        if any(key in row for key in ("listing", "table_row", "power", "quantity")):
            return 5
        if row.get("linked"):
            return 3
        path = row.get("path", "")
        context = path + " " + row.get("section", "") + " " + row["text"]
        matched = coverage(parsed, context)
        if parsed.inventory:
            return 4 if matched == len(parsed.groups) and not NOISE.search(path) else 0
        if matched == len(parsed.groups):
            return 4
        if NOISE.search(path):
            return 0
        if matched and focus.groups and not coverage(focus, context):
            return 0
        if matched and (matched * 2 >= len(parsed.groups) or scores.get(i, 0) >= 0.5):
            return 2
        if scores.get(i, 0) >= 0.55 and not parsed.metric:
            return 1
        return 0

    weights = {i: priority(i) for i in rank}
    best = max(weights.values(), default=0)
    return sorted(
        (i for i in rank if weights[i] and (weights[i] >= min(3, best))),
        key=lambda i: -weights[i],
    )


def stated_counts(rows, parsed, limit):
    """Quote scoped quantities verbatim. Never sum statements or infer a total."""
    if not parsed.groups:
        return
    citations = []
    seen = set()
    for r in rows:
        path = r.get("path", "")
        if PurePosixPath(path).suffix not in {".md", ".rst", ".txt"} or NOISE.search(
            path
        ):
            continue
        text = r["text"]
        # No model numbers ("items 51-123"), object ids, ranges, or dates.
        if SCOPE.search(text) or not re.fullmatch(r"[\w .,!?—–:]+", text):
            continue
        match = re.fullmatch(
            r"(?i)(?:(?:в|на) (?:игре|проекте|списке|каталоге|репозитории|системе|приложении) |[\w ]{1,48} (?:содержит|включает|насчитывает|has|contains|includes) |there are )"
            r"(?:всего |ровно )?([0-9]{1,6}) ([^.!?\d]+)[.!]?",
            text,
        )
        if (
            match
            and len(WORDS.findall(match[2])) == len(parsed.groups)
            and covers(parsed, match[2])
            and text not in seen
        ):
            citations.append(
                {
                    "path": path,
                    "line": r["line"],
                    "end_line": r.get("end_line", r["line"]),
                    "quote": text,
                }
            )
            seen.add(text)
    if citations:
        return {
            "status": "LIST",
            "citations": citations[:limit],
            "more": len(citations) > limit,
        }

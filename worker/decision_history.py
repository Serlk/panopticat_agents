"""Line references only, scoped to an operator's published profile and Git tree."""

import re
from pathlib import PurePosixPath

from . import file_view, structure
from .policy import require

# Closed vocabulary. Never use document text as status, a label or an approval.
LABELS = {
    "context": ("context", "контекст", "предпосылки"),
    "decision": ("decision", "решение", "принятое решение", "chosen option"),
    "rationale": (
        "rationale",
        "motivation",
        "decision drivers",
        "обоснование",
        "причины выбора",
        "мотивация",
    ),
    "alternatives": (
        "alternatives",
        "considered options",
        "alternatives considered",
        "альтернативы",
        "рассмотренные варианты",
        "рассмотренные альтернативы",
    ),
    "constraints": ("constraints", "ограничения"),
    "consequences": ("consequences", "последствия"),
    "revision": (
        "revision history",
        "supersedes",
        "superseded by",
        "история изменений",
        "пересмотр",
        "заменяет",
    ),
}
LABEL = {value: kind for kind, values in LABELS.items() for value in values}
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
MAX_SECTIONS = 24
MAX_BATCH = 512 * 1024


def candidate(path):
    return PurePosixPath(path).suffix.lower() == ".md" and bool(
        structure.DECISION.search(path)
    )


def outline(text):
    """Recognize standalone ATX headings, stopping at any intervening heading."""
    lines = text.splitlines()
    result = []
    fence = ""
    comment = False
    for n, line in enumerate(lines, 1):
        if fence:
            if re.fullmatch(
                r" {0,3}" + fence[0] + "{" + str(len(fence)) + ",}[ \t]*", line
            ):
                fence = ""
            continue
        if comment or "<!--" in line:
            comment = (
                line.rfind("-->") < line.rfind("<!--")
                if "<!--" in line
                else "-->" not in line
            )
            continue
        if marker := FENCE.match(line):
            fence = marker[1]
            continue
        heading = HEADING.match(line)
        if not heading:
            continue
        if result and result[-1]["end"] == len(lines):
            result[-1]["end"] = n - 1
        title = heading[1].strip().rstrip("#").strip().removesuffix(":").casefold()
        if kind := LABEL.get(title):
            if len(result) == MAX_SECTIONS:
                return {"sections": result, "limited": True}
            result.append({"kind": kind, "line": n, "end": len(lines)})
    return {"sections": result, "limited": False}


def _checked(git, blobs):
    """At most one bounded batch per page. Reject truncated or extra frames."""
    selected = {}
    total = 0
    answers = {}
    for oid, size in blobs.items():
        if size > file_view.PREVIEW:
            answers[oid] = {"status": "TOO_LARGE"}
        elif total + size > MAX_BATCH:
            answers[oid] = {"status": "LIMITED"}
        else:
            selected[oid] = size
            total += size
    if not selected:
        return answers
    raw = git.git(
        "cat-file",
        "--batch",
        data=b"".join(oid.encode() + b"\n" for oid in selected),
        limit=total + 128 * len(selected),
    )
    pos = 0
    for oid, size in selected.items():
        header = f"{oid} blob {size}\n".encode()
        require(raw.startswith(header, pos), "invalid Git batch")
        start = pos + len(header)
        pos = start + size + 1
        require(raw[pos - 1 : pos] == b"\n", "invalid Git blob")
        checked = file_view.text_preview(raw[start : pos - 1], None)
        if checked["status"] == "TEXT":
            answers[oid] = {"status": "INDEXED", "text": checked["content"]}
        else:
            answers[oid] = {"status": "UNAVAILABLE"}
    require(pos == len(raw), "unexpected Git batch data")
    return answers


def inspect(git, revision, blobs):
    """Only allowlisted labels and positions can enter the operator projection."""
    result = {}
    for oid, record in _checked(git, blobs).items():
        result[oid] = {"status": record["status"]}
        if record["status"] == "INDEXED":
            result[oid].update(outline(record["text"]))
    return result


def compare_sections(before, after):
    """Compare exact section bytes including line endings, never an approximate match."""
    outlines = [outline(t) for t in (before, after)]
    result = {
        "identical": before == after,
        "limited": any(r["limited"] for r in outlines),
        "sections": [],
    }
    if result["limited"]:
        return result
    groups = []
    for doc in outlines:
        kinds = {}
        for span in doc["sections"]:
            kinds.setdefault(span["kind"], []).append([span["line"], span["end"]])
        groups.append(kinds)
    lines = [t.splitlines(keepends=True) for t in (before, after)]
    for kind in dict.fromkeys([*groups[0], *groups[1]]):
        left, right = (side.get(kind, []) for side in groups)
        if max(len(left), len(right)) > 1:
            change = "AMBIGUOUS"
        elif not left:
            change = "ADDED"
        elif not right:
            change = "REMOVED"
        else:
            a, b = (
                rows[span[0] - 1 : span[1]]
                for rows, span in zip(lines, (left[0], right[0]), strict=True)
            )
            change = "UNCHANGED" if a == b else "CHANGED"
        result["sections"].append(
            {"kind": kind, "before": left, "after": right, "change": change}
        )
    return result


def compare_git(git, path, sources):
    """Exact literal paths, regular blobs only. No current-HEAD fallback."""
    from . import git_safe

    blobs = {}
    ids = []
    for rev, expected in sources:
        raw = git.git(
            "--literal-pathspecs", "ls-tree", "-zl", "--full-tree", rev, "--", path
        )
        meta, sep, name = raw.partition(b"\t")
        require(sep and name == path.encode() + b"\0", "missing decision")
        mode, kind, oid, size = meta.decode("ascii").split()
        require(
            mode in ("100644", "100755")
            and kind == "blob"
            and git_safe.HASH.fullmatch(oid)
            and (expected is None or expected == oid)
            and size.isdigit()
            and int(size) <= file_view.PREVIEW,
            "invalid decision",
        )
        ids.append(oid)
        blobs[oid] = int(size)
    data = _checked(git, blobs)
    require(all(data[oid]["status"] == "INDEXED" for oid in ids), "unavailable source")
    return compare_sections(*(data[oid]["text"] for oid in ids))

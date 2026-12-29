"""Bounded structure extraction. No project imports, persistent source or commands."""

import json
import re
import subprocess
import sysconfig
from pathlib import Path, PurePosixPath

from . import file_view, trees
from .policy import require
from .syntax_reader import LANG

GRAMMARS = (
    "tree_sitter",
    "tree_sitter_c",
    "tree_sitter_cpp",
    "tree_sitter_gdscript",
    "tree_sitter_typescript",
    "tree_sitter_javascript",
    "tree_sitter_rust",
)
TEST = re.compile(
    r"(^|/)(?:tests?|specs?)/|(?:^|/|[._])(?:test|spec)[._]|_test\.", re.IGNORECASE
)
DECISION = re.compile(r"decision|/adr/|^adr/|решени", re.IGNORECASE)
ASSET = {
    ".png",
    ".jpg",
    ".webp",
    ".glb",
    ".gltf",
    ".ogg",
    ".wav",
    ".blend",
    ".obj",
    ".fbx",
    ".svg",
    ".tscn",
    ".tres",
}
EXCLUDE = {"node_modules", "target", "dist", "vendor", "__pycache__", "build"}
WORDS = re.compile(r"[^\W_]{2,64}")
TOKEN = re.compile(r"(?<=[a-z])(?=[A-Z])")


def suitable(path, exclude, game):
    from . import memory

    p = PurePosixPath(path)
    return (
        len(path) <= 220
        and p.suffix.lower() in memory.CODE | memory.DOCS | ASSET
        and not any(part.startswith(".") or part in EXCLUDE for part in p.parts)
        and file_view.permitted(path, exclude, game)
        and memory.safe(path)
    )


def parse(documents, *, review=False):
    if not documents:
        return []
    lib = Path(sysconfig.get_path("platlib"))
    cmd = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--ro-bind",
        str(Path(__file__).with_name("syntax_reader.py")),
        "/reader.py",
    ]
    if review and isinstance(documents, dict):
        cmd += [
            "--ro-bind",
            str(Path(__file__).with_name("python_calls.py")),
            "/review/python_calls.py",
        ]
    for name in () if review else GRAMMARS:
        directory = lib / name
        if directory.is_dir() and not directory.is_symlink():
            cmd += ["--ro-bind", str(directory), "/grammars/" + name]
    cmd += [
        "--remount-ro",
        "/",
        "--",
        "/usr/bin/prlimit",
        "--as=201326592",
        "--cpu=1" if review else "--cpu=3",
        "--nproc=1",
        "--",
        "/usr/bin/python3",
        "-I",
        "-S",
        "-B",
        "/reader.py",
    ]
    if review:
        cmd.append("--python-review")
    out = subprocess.run(
        cmd,
        input=trees.pack(documents),
        env={"LC_ALL": "C.UTF-8"},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=0.9 if review else 5,
        check=True,
    )
    require(len(out.stdout) <= 8 * 1024**2, "parser budget")
    rows = json.loads(out.stdout)
    if review and isinstance(documents, dict):
        require(
            isinstance(rows, dict)
            and isinstance(rows.get("files"), list)
            and len(rows["files"]) == len(documents["pairs"]),
            "incomplete review",
        )
    else:
        require(len(rows) == len(documents), "incomplete parse")
    return rows


def terms(text):
    from .retrieval import roots

    return set(roots(TOKEN.sub(" ", text))) | set(WORDS.findall(text.casefold()))


def segments(path, text, syntax):
    """Definition spans for navigation. Bounded names/calls for ranking only."""
    from . import memory

    p = PurePosixPath(path)
    lines = text.splitlines()
    kind = "test" if TEST.search(path) else "code"
    if p.suffix.lower() in memory.DOCS:
        kind = (
            "decision"
            if DECISION.search(path)
            else "architecture"
            if re.search("architecture|design|map", path, re.IGNORECASE)
            else "doc"
        )
        syntax = [
            (i, i, line.strip("# ")[:100], False)
            for i, line in enumerate(lines, 1)
            if line.startswith("#")
        ]
    definitions = []
    refs = []
    for start, end, name, is_ref in syntax:
        if not (1 <= start <= end <= len(lines) and memory.safe(name)):
            continue
        if is_ref:
            refs.append((start, name))
        else:
            definitions.append((start, end, name))
    if kind in {"code", "test"} and not definitions:
        definitions = [
            (n, n, m[1][:64])
            for n, line in enumerate(lines, 1)
            if (m := memory.SYMBOL.match(line.strip()))
        ]
    if not definitions or (refs and refs[0][0] < definitions[0][0]):
        definitions.insert(
            0,
            (1, max(1, (definitions[0][0] - 1 if definitions else len(lines))), p.stem),
        )
    for i, (start, end, name) in enumerate(definitions[:512]):
        if kind not in {"code", "test"} or start == end:
            end = max(
                end,
                definitions[i + 1][0] - 1 if i + 1 < len(definitions) else len(lines),
            )
        calls = list(
            dict.fromkeys(r for num, r in refs if start <= num <= end and r != name)
        )[:32]
        yield {
            "kind": kind,
            "path": path,
            "line": start,
            "end_line": end,
            "symbol": name,
            "refs": calls,
        }


def extract(blobs, *, syntax=True):
    """One bounded parser process per page of validated UTF-8 blobs."""
    from . import memory

    texts = {}
    native = []
    for path, blob in blobs.items():
        preview = file_view.text_preview(blob, "")
        if preview["status"] != "TEXT" or not blob:
            continue
        texts[path] = preview["content"]
        if syntax and PurePosixPath(path).suffix.lower() in set(LANG) | {".py"}:
            native.append(path)
    parsed = dict(
        zip(
            native,
            parse([(PurePosixPath(n).suffix.lower(), texts[n]) for n in native]),
            strict=True,
        )
    )
    result = {}
    for path, text in texts.items():
        result[path] = [
            row
            for row in segments(path, text, parsed.get(path, []))
            if memory.safe(row["symbol"])
        ]
    return result

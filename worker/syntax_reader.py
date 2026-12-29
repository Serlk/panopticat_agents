"""Standalone syntax reader. Runs without a repository mount or network."""

import ast
import base64
import copy
import json
import re
import sys
import time
from functools import lru_cache

LANG = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".gd": "gdscript",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
}
DECL = {
    "class_definition",
    "function_definition",
    "function_declaration",
    "function_item",
    "struct_item",
    "class_declaration",
    "method_definition",
    "class_specifier",
    "struct_specifier",
    "interface_declaration",
    "enum_item",
    "trait_item",
    "enum_declaration",
    "type_alias_declaration",
}
CALL = {
    "call_expression",
    "call",
    "new_expression",
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "use_declaration",
    "preproc_include",
}
IDENT = re.compile(r"[a-zA-Z_]\w{1,79}")


@lru_cache(maxsize=10)
def parser(lang):
    import tree_sitter as ts

    mod = __import__("tree_sitter_" + ("typescript" if lang == "tsx" else lang))
    method = "language_" + lang if lang in ("tsx", "typescript") else "language"
    return ts.Parser(ts.Language(getattr(mod, method)()))


def python_tree(text):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.lineno, node.end_lineno, node.name, False
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name:
                yield node.lineno, node.lineno, name, True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in [getattr(node, "module", None), *(n.name for n in node.names)]:
                if name:
                    yield node.lineno, node.lineno, name.split(".")[-1], True


def native_tree(ext, text):
    tree = parser(LANG[ext]).parse(text.encode())
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        typ = node.type
        first = node.start_point.row + 1
        if typ in DECL or (
            typ == "variable_declarator"
            and any(
                n.type in {"arrow_function", "function_expression"}
                for n in node.named_children
            )
        ):
            name = node.child_by_field_name("name") or node.child_by_field_name(
                "declarator"
            )
            while name and name.child_by_field_name("declarator"):
                name = name.child_by_field_name("declarator")
            if name:
                yield (
                    first,
                    node.end_point.row + 1,
                    name.text.decode().split("::")[-1],
                    False,
                )
        elif typ in CALL:
            target = (
                node.child_by_field_name("function")
                or node.child_by_field_name("source")
                or node.child_by_field_name("path")
                or node.named_child(0)
            )
            if target:
                words = IDENT.findall(target.text[:160].decode(errors="ignore"))
                if words:
                    yield first, first, words[-1], True


def parse(ext, text):
    try:
        if ext == ".py":
            entries = python_tree(text)
        elif ext in LANG:
            entries = native_tree(ext, text)
        else:
            return []
        rows = []
        for start, end, name, ref in entries:
            if IDENT.fullmatch(name):
                rows.append([start, end, name, ref])
            if len(rows) >= 2048:
                break
        return sorted(rows)
    except (
        ValueError,
        TypeError,
        SyntaxError,
        ImportError,
        RecursionError,
        OverflowError,
        UnicodeError,
    ):
        return []


def _declarations(raw):
    """Compare direct declarations only. Never import project modules or evaluate defaults."""
    tree = ast.parse(base64.b64decode(raw, validate=True))
    definitions = {}
    public = {}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update((0, None, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.update(
                (node.level, node.module or "", alias.name) for alias in node.names
            )

    def visit(body, scope=(), exposed=True):
        for node in body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            key = (*scope, node.name)
            if key in definitions:
                # A repeated name can indicate overloads, property setters or redefinitions.
                raise ValueError("ambiguous declaration")
            visible = exposed and (
                not node.name.startswith("_")
                or (scope and node.name in {"__init__", "__new__", "__call__"})
            )
            header = copy.copy(node)
            header.body = []
            signature = ast.dump(header)
            if visible:
                public[key] = signature
            body = node.body
            if isinstance(node, ast.ClassDef):
                visit(body, key, visible)
                # A method-only edit counts once. Keep class attributes and other statements.
                body = [
                    n
                    for n in body
                    if not isinstance(
                        n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                    )
                ]
            # Reuse the header. Walking the declaration twice dominates large batches.
            definitions[key] = (signature, tuple(map(ast.dump, body)))

    visit(tree.body)
    return definitions, public, imports


def python_changes(before, after):
    """Only integer counts leave the reader. A failed parse is not an empty module."""
    try:
        old, exported, prior = _declarations(before)
        new, current, imports = _declarations(after)
        return {
            "added": len(new.keys() - old.keys()),
            "removed": len(old.keys() - new.keys()),
            "modified": sum(old[k] != new[k] for k in old.keys() & new.keys()),
            "public_removed": len(exported.keys() - current.keys()),
            "public_changed": sum(
                exported[k] != current[k] for k in exported.keys() & current.keys()
            ),
            "imports_added": len(imports - prior),
            "imports_removed": len(prior - imports),
        }
    except (
        ValueError,
        TypeError,
        SyntaxError,
        RecursionError,
        OverflowError,
        UnicodeError,
        LookupError,
    ):
        return None


def review_batch(pairs):
    # Leave headroom for the last file and serialization under the hard process limit.
    end = time.monotonic() + 0.6
    rows = [None] * len(pairs)
    for index, pair in enumerate(pairs):
        if time.monotonic() >= end:
            break
        rows[index] = python_changes(*pair)
    return rows


if __name__ == "__main__":
    sys.path.insert(0, "/grammars")
    inputs = json.load(sys.stdin)
    if sys.argv[1:] == ["--python-review"]:
        if isinstance(inputs, dict):
            deadline = time.monotonic() + 0.68
            rows = review_batch(inputs["pairs"])
            calls = None
            if time.monotonic() < deadline and any(
                r and r["public_changed"] for r in rows
            ):
                sys.path.insert(0, "/review")
                try:
                    import python_calls

                    calls = python_calls.assess(inputs["pairs"], rows, inputs, deadline)
                except (
                    ImportError,
                    ValueError,
                    TypeError,
                    SyntaxError,
                    RecursionError,
                    OverflowError,
                    UnicodeError,
                    LookupError,
                ):
                    pass
            print(json.dumps({"files": rows, "calls": calls}))
        else:
            print(json.dumps(review_batch(inputs)))
    else:
        print(json.dumps([parse(*row) for row in inputs]))

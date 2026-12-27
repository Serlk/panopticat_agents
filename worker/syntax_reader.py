"""Standalone syntax reader. Runs without a repository mount or network."""

import ast
import json
import re
import sys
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


if __name__ == "__main__":
    sys.path.insert(0, "/grammars")
    print(json.dumps([parse(*row) for row in json.load(sys.stdin)]))

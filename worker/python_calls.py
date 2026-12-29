"""Static argument binding. Loaded only inside the isolated Python review reader."""

import ast
import base64
import time
from collections import Counter
from inspect import Parameter as P
from inspect import Signature

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef)
DYNAMIC = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
MAX_CALLS = 2048


def signature(node):
    """Only parameter kinds and default presence matter. Never evaluate an expression."""
    args = node.args
    positional = args.posonlyargs + args.args
    required = len(positional) - len(args.defaults)
    params = [
        P(
            arg.arg,
            P.POSITIONAL_ONLY if i < len(args.posonlyargs) else P.POSITIONAL_OR_KEYWORD,
            default=P.empty if i < required else None,
        )
        for i, arg in enumerate(positional)
    ]
    if args.vararg:
        params.append(P(args.vararg.arg, P.VAR_POSITIONAL))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(
            P(arg.arg, P.KEYWORD_ONLY, default=P.empty if default is None else None)
        )
    if args.kwarg:
        params.append(P(args.kwarg.arg, P.VAR_KEYWORD))
    return Signature(params)


def module(path):
    parts = path[:-3].split("/")
    if not all(name.isidentifier() for name in parts):
        return None
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


def import_base(node, path, name):
    if not node.level:
        return node.module
    package = name.split(".")
    if not path.endswith("/__init__.py"):
        package.pop()
    if len(package) < node.level:
        return None
    return ".".join(
        package[: len(package) - node.level + 1]
        + ([node.module] if node.module else [])
    )


def local_nodes(body):
    """Do not resolve calls through closures, nested scopes or comprehensions."""
    stack = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (*SCOPES, *DYNAMIC)):
            stack.extend(ast.iter_child_nodes(node))


def bound(nodes):
    # A conditional or duplicate binding makes its name ambiguous throughout the scope.
    names = Counter()
    for node in nodes:
        if isinstance(node, SCOPES):
            names[node.name] += 1
        elif isinstance(node, ast.alias):
            names[node.asname or node.name.split(".")[0]] += 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names[node.id] += 1
        elif isinstance(node, ast.Attribute) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                names[root.id] += 1
        elif (
            isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name
        ):
            names[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names[node.rest] += 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
    return names


def parse(raw):
    tree = ast.parse(base64.b64decode(raw, validate=True))
    names = bound(local_nodes(tree.body))
    # Assignments to globals, including walruses inside comprehensions, can
    # affect lookups in other scopes. Do not infer the order of effects.
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
        elif isinstance(node, ast.NamedExpr):
            names[node.target.id] += 1
    return tree, names


def functions(parsed):
    tree, names = parsed
    if "*" in names:
        return {}
    return {
        node.name: signature(node)
        for node in tree.body
        if isinstance(node, FUNCTIONS)
        and not node.name.startswith("_")
        and not node.decorator_list
        and names[node.name] == 1
    }


def aliases(parsed, path, name, targets):
    tree, names = parsed
    direct = {}
    modules = {}
    if "*" in names:
        return direct, modules
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            if (name, node.name) in targets:
                direct[node.name] = (
                    (name, node.name),
                    node.end_lineno,
                    node.end_col_offset,
                )
        elif isinstance(node, ast.Import):
            for item in node.names:
                key = item.asname or item.name.split(".")[0]
                if names[key] == 1:
                    modules[key] = (
                        item.name if item.asname else key,
                        item.name,
                        node.end_lineno,
                        node.end_col_offset,
                    )
        elif isinstance(node, ast.ImportFrom):
            parent = import_base(node, path, name)
            if not parent:
                continue
            for item in node.names:
                key = item.asname or item.name
                if names[key] != 1:
                    continue
                if (parent, item.name) in targets:
                    direct[key] = (
                        (parent, item.name),
                        node.end_lineno,
                        node.end_col_offset,
                    )
                # "from pkg import child" may resolve an object defined by
                # pkg/__init__.py. It does not prove a submodule binding.
    return direct, modules


def resolve(expr, direct, modules, blocked):
    if isinstance(expr, ast.Name) and expr.id not in blocked:
        return direct.get(expr.id)
    if not isinstance(expr, ast.Attribute):
        return None
    obj = expr.value
    parts = []
    while isinstance(obj, ast.Attribute):
        parts.append(obj.attr)
        obj = obj.value
    if isinstance(obj, ast.Name) and obj.id not in blocked and obj.id in modules:
        root, imported, line, col = modules[obj.id]
        path = ".".join([root, *reversed(parts)])
        if path == imported:
            return (path, expr.attr), line, col
    return None


def calls(parsed, path, name, targets):
    direct, modules = aliases(parsed, path, name, targets)
    shapes = Counter()
    unknown = 0
    if not (direct or modules):
        return shapes, unknown
    tree, _ = parsed
    scopes = [(tree.body, set())]
    for node in tree.body:
        for fn in node.body if isinstance(node, ast.ClassDef) else [node]:
            if isinstance(fn, FUNCTIONS):
                blocked = set(bound(local_nodes(fn.body)))
                blocked.update(
                    arg.arg for arg in ast.walk(fn.args) if isinstance(arg, ast.arg)
                )
                blocked.update(
                    n.target.id for n in ast.walk(fn) if isinstance(n, ast.NamedExpr)
                )
                scopes.append((fn.body, blocked))
    for body, blocked in scopes:
        for call in local_nodes(body):
            if not isinstance(call, ast.Call):
                continue
            resolved = resolve(call.func, direct, modules, blocked)
            if not resolved:
                continue
            key, line, col = resolved
            if body is tree.body and (call.lineno, call.col_offset) < (line, col):
                continue
            if key not in targets:
                continue
            keywords = [item.arg for item in call.keywords]
            if (
                None in keywords
                or len(set(keywords)) != len(keywords)
                or any(isinstance(arg, ast.Starred) for arg in call.args)
            ):
                unknown += 1
                continue
            shapes[(key, len(call.args), tuple(sorted(keywords)))] += 1
    return shapes, unknown


def accepts(sig, n, keywords):
    try:
        sig.bind(*([None] * n), **dict.fromkeys(keywords))
        return True
    except TypeError:
        return False


def assess(pairs, rows, context, end):
    """A possible regression requires matching target and call shape in both trees."""
    if not any(row and row["public_changed"] for row in rows):
        return None
    partial = context["partial"] or any(row is None for row in rows)
    targets = {}
    for path, pair, row in zip(context["names"], pairs, rows, strict=True):
        if time.monotonic() >= end:
            return None
        name = module(path)
        if (
            not name
            or not row
            or not row["public_changed"]
            or path in context["ambiguous"]
        ):
            continue
        old, new = (functions(parse(raw)) for raw in pair)
        for key in old.keys() & new.keys():
            if old[key] != new[key]:
                targets[name, key] = old[key], new[key]
    if not targets:
        return None
    stats = {"files": 0, "callers": 0, "checked": 0, "conflicts": 0, "uncertain": 0}
    inputs = list(zip(context["names"], pairs, strict=True))
    inputs.extend((path, (raw, raw)) for path, raw in context["consumers"])
    remaining = MAX_CALLS
    for path, (before, after) in inputs:
        if time.monotonic() >= end:
            partial = True
            break
        name = module(path)
        if not name or not before or not after or path in context["ambiguous"]:
            partial = True
            continue
        try:
            now, unknown = calls(parse(after), path, name, targets)
            prior = (
                now
                if before == after or not now
                else calls(parse(before), path, name, targets)[0]
            )
        except (
            ValueError,
            TypeError,
            SyntaxError,
            RecursionError,
            OverflowError,
            UnicodeError,
            LookupError,
        ):
            partial = True
            continue
        stats["files"] += 1
        stats["uncertain"] += unknown
        counted = bool(unknown)
        stats["callers"] += int(counted)
        for (key, n, keywords), count in now.items():
            if time.monotonic() >= end or remaining == 0:
                return stats | {"partial": True}
            if not counted:
                stats["callers"] += 1
                counted = True
            if count > remaining:
                partial = True
                count = remaining
            remaining -= count
            common = min(count, prior[key, n, keywords])
            old, new = targets[key]
            if not common or not accepts(old, n, keywords):
                stats["uncertain"] += count
                continue
            stats["checked"] += common
            stats["uncertain"] += count - common
            if not accepts(new, n, keywords):
                stats["conflicts"] += common
    return stats | {"partial": partial}

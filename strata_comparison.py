"""Owner-only, read-only paired source navigation study. No new grants or automatic promotion."""

import argparse
import ast
import asyncio
import hashlib
import itertools
import json
import os
import re
import shlex
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worker import ipc, policy, strata, strata_access, supervision, trees
from worker.engine import Engine
from worker.policy import require
from worker.strata_profiles import GLIMMER, QWEN

PROTOCOL = "strata-navigation-answers-v1"
EXCLUDE = re.compile(
    r"(?i)secret|cred|auth|config|login|password|token|key|vpn|ssh|customer|account|billing|private|production|profile|settings"
)
UNSAFE = re.compile(
    r"(?i)password|credential|api_key|private|customer|https?://|secret|ssh|access.token|@.*\.com|/home/"
)
MODELS = {"qwen": QWEN, "glimmer": GLIMMER}


def examples(path, revision, code):
    """Build deterministic answers locally. Never send the answer key."""
    try:
        tree = ast.parse(code)
    except (ValueError, SyntaxError, RecursionError):
        return
    lines = code.splitlines()
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for f in ast.walk(tree):
        if not isinstance(f, functions) or not 6 <= f.end_lineno - f.lineno <= 40:
            continue
        if any(
            isinstance(n, (*functions, ast.ClassDef, ast.Lambda)) and n is not f
            for n in ast.walk(f)
        ):
            continue
        calls = {}
        for statement in f.body:
            for node in ast.walk(statement):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                ):
                    calls.setdefault(ast.unparse(node.func), []).append(node.lineno)
        picks = [
            (name, ns[0])
            for name, ns in calls.items()
            if len(ns) == 1
            and f.lineno < ns[0] <= f.end_lineno
            and name in lines[ns[0] - 1]
        ]
        if not picks:
            continue
        name, n = picks[-1]
        evidence = (
            path
            + "@"
            + revision[:12]
            + "\n"
            + "\n".join(
                f"{i + 1} {lines[i]}" for i in range(f.lineno - 1, f.end_lineno)
            )
        )
        if (
            UNSAFE.search(evidence)
            or len(evidence.encode()) > 3584
            or policy.clean(evidence, len(evidence)) != evidence
        ):
            continue
        query = f"Identify the function containing the direct call to {name} and cite its call site. Use only numbered source lines in evidence. Return exactly one JSON object with fields function (unqualified function name), path (file path without revision), line (integer call line), quote (verbatim stripped source line without number). No Markdown."
        yield (
            {"question": query, "evidence": evidence},
            {
                "function": f.name,
                "path": path,
                "line": n,
                "quote": lines[n - 1].strip(),
            },
        )


def cases(root, revision, bound, paths):
    require(0 < len(paths) <= 128 and len(paths) == len(set(paths)), "invalid scope")
    require(
        all(
            re.fullmatch(r"[a-zA-Z0-9_./-]+\.py", p) and not EXCLUDE.search(p)
            for p in paths
        ),
        "unsupported path",
    )
    index = strata_access.index(root, revision, paths)
    require(set(index) == set(paths), "not in approved snapshot")
    for path in sorted(index):
        try:
            files, _ = strata_access.materialize(
                root, index, "head -c 4096 -- " + shlex.quote(path), bound
            )
        except (ValueError, KeyError):
            continue
        yield from itertools.islice(
            examples(path, revision, trees.raw(files[path]).decode()), 3
        )


def grade(text, target):
    try:
        reply = strata.parse(text)
    except strata.Failure:
        return "format"
    if (
        not isinstance(reply, dict)
        or reply.keys() != target.keys()
        or type(reply["line"]) != int
        or not all(isinstance(reply[k], str) for k in ("function", "path", "quote"))
    ):
        return "format"
    if reply["function"] != target["function"]:
        return "fact"
    return "exact" if reply == target else "reference"


def summarize(rows):
    require(0 < len(rows) <= 50, "invalid sample")
    elapsed = [r["seconds"] for r in rows if r["outcomes"][-1] == "exact"]
    return {
        "n": len(rows),
        "first": sum(r["outcomes"][0] == "exact" for r in rows),
        "verified": len(elapsed),
        "corrections": sum(len(r["outcomes"]) > 1 for r in rows),
        "errors_per_response": {
            k: sum(r["outcomes"].count(k) for r in rows)
            for k in ("format", "fact", "reference", "length")
        },
        "verified_median_seconds": statistics.median(elapsed) if elapsed else None,
        "total_seconds": round(sum(r["seconds"] for r in rows), 3),
        "tool_errors": None,
    }


async def run(args):
    e = Engine(policy.load(), existing=True)

    def scope():
        require(
            policy.load() == e.cfg
            and not supervision.local_policy(e, args.project, shared=True),
            "policy changed",
        )
        root = e.read_project(args.project, shared=True)
        require(
            root.root == Path.cwd()
            and strata_access.revision(root)[0] == args.revision,
            "scope changed",
        )
        return root

    root = scope()
    series = list(
        itertools.islice(
            cases(root, args.revision, e.cfg.bound, args.paths), args.count
        )
    )
    require(
        len(series) == args.count
        and len({r["evidence"] for r, _ in series}) == args.count,
        "not enough distinct examples",
    )
    digest = hashlib.sha256(
        trees.pack(
            [PROTOCOL, args.project, root.pin, args.revision, args.paths, series]
        )
    ).hexdigest()
    print(
        json.dumps(
            {
                "count": len(series),
                "files": len({t["path"] for _, t in series}),
                "plan": digest,
            }
        ),
        flush=True,
    )
    if not args.model:
        return
    model = MODELS[args.model]
    require(
        args.confirm == digest and model == e.cfg.strata.model, "plan or model mismatch"
    )
    rows = []
    for payload, target in series:
        start = time.monotonic()
        outcomes = []
        for attempt in range(2):
            require(scope() == root, "changed project")
            reply = await ipc.call("strata_advice", payload)
            require(
                reply.get("status") == "ok"
                and reply.get("model") == model
                and scope() == root,
                "unavailable or changed model",
            )
            code = (
                "length" if reply.get("truncated") else grade(reply["answer"], target)
            )
            outcomes.append(code)
            if code == "exact" or attempt or code == "length":
                break
            # Correction has no target text, IDs, hidden diff or rejected response.
            payload = payload | {
                "question": payload["question"]
                + " Previous response failed "
                + code
                + " validation. Recheck the object and verbatim call site. If unsupported return {}."
            }
        row = {"outcomes": outcomes, "seconds": round(time.monotonic() - start, 3)}
        rows.append(row)
        print(json.dumps({"model": model, "position": len(rows), **row}), flush=True)
    print(json.dumps({"plan": digest, "model": model, **summarize(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--count", type=int, choices=range(30, 51), default=30)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--confirm")
    parser.add_argument("paths", nargs="+")
    try:
        asyncio.run(run(parser.parse_args()))
    except (OSError, ValueError, RuntimeError, KeyError, strata.Failure) as exc:
        print("Stopped without promotion", type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    os.umask(0o077)
    main()

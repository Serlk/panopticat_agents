"""Offline baseline for the worker repository. Full integration suite is separate."""

import ast
import json
import tomllib
from pathlib import Path

for path in [
    *Path("worker").glob("*.py"),
    *Path("tests").glob("*.py"),
    *Path(".").glob("*.py"),
]:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "shell":
            assert isinstance(node.value, ast.Constant) and node.value.value is False
assert (
    tomllib.loads(Path("config.example.toml").read_text())["network_policy"]
    == "offline-executor"
)
assert list(json.loads(Path("worker/mcp.json").read_text())["mcpServers"]) == [
    "workspace"
]
assert len(list(Path("skills/kimi").glob("*/SKILL.md"))) == 11
assert len(list(Path("skills/codex").glob("*/SKILL.md"))) == 5
print("Parsed source, verified launch and policy invariants")

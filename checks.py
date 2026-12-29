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
templates = tomllib.loads(Path("worker/templates.toml").read_text())
assert "generic" in templates
assert all(
    {"categories", "tools", "modules", "review", "checks"} <= set(t)
    for t in templates.values()
)
# The offline Git export intentionally omits the trusted skill trees.
if Path.cwd() == Path("/work") and Path("/inside.py").is_file():
    assert not Path("skills/codex").exists() and not Path("skills/kimi").exists()
else:
    assert len(list(Path("skills/kimi").glob("*/SKILL.md"))) == 11
    assert {p.parent.name for p in Path("skills/codex").glob("*/SKILL.md")} == {
        "kimi-integration",
        "kimi-orchestrator",
        "kimi-parallel",
        "kimi-reviewer",
        "kimi-token-optimizer",
        "project-coordination",
    }
print("Parsed source, verified launch and policy invariants")

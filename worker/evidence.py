"""Project facts from fixed working-tree markers. No recursive walk or file reads."""

import os
import stat
from contextlib import ExitStack
from pathlib import Path

_STACK = {
    "Python": (
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "pytest.ini",
        "entry.py",
    ),
    "Node.js": ("package.json",),
    "TypeScript": ("tsconfig.json",),
    "Vite": ("vite.config.ts", "vite.config.js", "vite.config.mjs"),
    "Rust": ("Cargo.toml",),
    "Go": ("go.mod",),
    "CMake": ("CMakeLists.txt",),
    "Maven": ("pom.xml",),
    "Gradle": ("build.gradle", "build.gradle.kts"),
    ".NET": ("global.json",),
    "PHP": ("composer.json",),
    "Godot": ("project.godot",),
    "Docker": ("Dockerfile", "compose.yaml", "compose.yml", "docker-compose.yml"),
    "Make": ("Makefile",),
}
_COMPONENTS = (
    "src",
    "frontend",
    "ui",
    "src-tauri",
    "backend",
    "server",
    "worker",
    "apps",
    "packages",
    "tests",
    "docs",
    "scripts",
    "assets",
)
_DOCUMENTS = (
    "README.md",
    "README.rst",
    "ARCHITECTURE.md",
    "DESIGN.md",
    "INSTALL.md",
    "DESKTOP.md",
    "CONFIGURATION.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
)
_FILES = dict.fromkeys(
    name for markers in (*_STACK.values(), _DOCUMENTS) for name in markers
)
_DIRECTORY_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_PATH


def _is_type(directory, name, check):
    try:
        return check(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode)
    except FileNotFoundError:
        return False


def inspect(root: Path):
    """Return bounded defaults for the read-only dashboard projection."""
    facts = {"status": "unavailable", "stack": [], "components": [], "documents": []}
    if not root.is_absolute() or root == Path(root.anchor) or ".." in root.parts:
        return facts
    with ExitStack() as descriptors:
        try:
            directory = os.open(root.anchor, _DIRECTORY_FLAGS)
            descriptors.callback(os.close, directory)
            for name in root.parts[1:]:
                directory = os.open(name, _DIRECTORY_FLAGS, dir_fd=directory)
                descriptors.callback(os.close, directory)
            files = {name for name in _FILES if _is_type(directory, name, stat.S_ISREG)}
            components = [
                name for name in _COMPONENTS if _is_type(directory, name, stat.S_ISDIR)
            ]
        except OSError:
            return facts
        stack = [
            {"name": name, "markers": [marker for marker in markers if marker in files]}
            for name, markers in _STACK.items()
            if files.intersection(markers)
        ]
        if "src-tauri" in components:
            stack.append({"name": "Tauri", "markers": ["src-tauri/"]})
        facts.update(
            status="ok",
            stack=stack,
            components=components,
            documents=[name for name in _DOCUMENTS if name in files],
        )
    return facts

from worker.evidence import inspect


def test_facts_use_only_fixed_names_and_types(tmp_path):
    (tmp_path / "package.json").touch()
    (tmp_path / "tsconfig.json").touch()
    (tmp_path / "vite.config.ts").touch()
    (tmp_path / "src-tauri").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "README.md").touch()
    (tmp_path / "SECURITY.md").mkdir()
    (tmp_path / ".env").touch()
    (tmp_path / "unknown.md").touch()
    (tmp_path / "src" / "go.mod").touch()
    assert inspect(tmp_path) == {
        "status": "ok",
        "stack": [
            {"name": "Node.js", "markers": ["package.json"]},
            {"name": "TypeScript", "markers": ["tsconfig.json"]},
            {"name": "Vite", "markers": ["vite.config.ts"]},
            {"name": "Tauri", "markers": ["src-tauri/"]},
        ],
        "components": ["src", "src-tauri"],
        "documents": ["README.md"],
    }


def test_facts_do_not_follow_marker_or_root_links(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "nested").mkdir()
    (actual / "README.md").touch()
    (tmp_path / "src").symlink_to(actual)
    (tmp_path / "README.md").symlink_to(actual / "README.md")
    assert inspect(tmp_path) == {
        "status": "ok",
        "stack": [],
        "components": [],
        "documents": [],
    }
    assert inspect(tmp_path / "src")["status"] == "unavailable"
    assert inspect(tmp_path / "src" / "nested")["status"] == "unavailable"

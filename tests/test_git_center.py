import os
import subprocess

import pytest

from worker import git_center as center
from worker import git_safe


def git(root, *args):
    return subprocess.check_output(
        [
            "/usr/bin/git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@localhost",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=root,
        env={
            "PATH": "/usr/bin",
            "HOME": "/empty",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "LC_ALL": "C",
        },
        stderr=subprocess.DEVNULL,
    )


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    return root


def monitor(repo):
    return git_safe.Git(git_safe.layout(repo, repo))


@pytest.mark.skipif(
    os.environ.get("TEST_ISOLATION") != "1", reason="requires Bubblewrap isolation"
)
def test_git_native(repo):
    runner = monitor(repo)
    status, files = center.read_status(runner)
    assert status["branch_state"] == "UNBORN"
    assert status["branch"] == "main" and not files
    (repo / "test.py").write_text("one\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "fixture")
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    (repo / "test.py").write_text("two\n")
    (repo / "file\nш.txt").write_text("three\n")
    runner = monitor(repo)
    status, files = center.read_status(runner)
    assert status["head"] == head
    assert (
        status["status"] == "DIRTY"
        and status["modified"] == 1
        and status["untracked"] == 1
    )
    assert {"test.py", "file\nш.txt"} == {item["path"] for item in files}
    assert center.commits(runner, "", 0)[0]["hash"] == head
    assert "-one" in center.diff(runner, "working", "", 0)["text"]


requires_isolation = pytest.mark.skipif(
    os.environ.get("TEST_ISOLATION") != "1", reason="requires Bubblewrap isolation"
)


def initial(root):
    (root / "plain.txt").write_text("first\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "root")
    return git(root, "rev-parse", "HEAD").decode().strip()


def test_porcelain_rename_and_conflict():
    headers, files = center.porcelain(
        b"# branch.head sample\x002 R. N... 100644 100644 100644 x y R100 "
        + "новый файл".encode()
        + b"\x00previous\nname\x00u UU N... 100644 100644 100644 100644 x y z conflict.txt\x00"
    )
    assert headers["branch.head"] == "sample"
    assert files[0]["path"] == "новый файл"
    assert files[0]["previous_path"] == "previous\nname"
    assert files[1]["kind"] == "conflict"


def test_rejected_gitdir_and_symlink(repo, tmp_path):
    other = tmp_path / "outside"
    other.mkdir()
    git(other, "init", "-q")
    linked = repo / "linked"
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {other / '.git'}\n")
    with pytest.raises(ValueError):
        git_safe.layout(linked, repo)
    (repo / "alias").symlink_to(other)
    with pytest.raises(ValueError):
        git_safe.layout(repo / "alias", repo)
    found = center.discover(repo)
    assert [item.root for item in found] == [repo]


@requires_isolation
def test_branches_and_remote_have_no_credentials(repo):
    base = initial(repo)
    git(
        repo,
        "remote",
        "add",
        "origin",
        "https://someone:local-demo@example.org/example/demo.git?secret=hidden",
    )
    git(repo, "update-ref", "refs/remotes/origin/main", base)
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    git(repo, "branch", "--set-upstream-to", "origin/main")
    (repo / "plain.txt").write_text("different\n")
    git(repo, "commit", "-qam", "second")
    runner = monitor(repo)
    data, _ = center.read_status(runner)
    assert data["remote_status"] == "STALE"
    assert data["remote_hosts"] == {"origin": "example.org"}
    assert data["upstream"] == "origin/main"
    assert data["ahead"] == 1 and data["behind"] == 0
    assert data["default_branch"] == "main" and data["known_remote_head"] == base
    assert "secret" not in repr(data) and "someone" not in repr(data)


@requires_isolation
def test_history_diffs_detached_worktrees_and_bare(repo):
    head = initial(repo)
    git(repo, "worktree", "add", "-qb", "sample", "linked")
    runner = monitor(repo)
    assert len(center.worktrees(runner)) == 2
    found = {item.root.name: item for item in center.discover(repo)}
    assert found["linked"].common == found["repo"].common
    link = git_safe.Git(found["linked"])
    status, _ = center.read_status(link)
    assert status["head"] == head and status["branch"] == "sample"
    git(repo, "checkout", "--detach", head)
    runner = monitor(repo)
    assert center.read_status(runner)[0]["branch_state"] == "DETACHED"
    assert (
        center.read_detail(runner, repo, "commit", head, "", 0)["files"][0]["path"]
        == "plain.txt"
    )
    assert "+first" in center.diff(runner, head, "", 0)["text"]
    git(repo, "clone", "-q", "--bare", ".", "mirror.git")
    bare = git_safe.Git(git_safe.layout(repo / "mirror.git", repo))
    assert center.read_status(bare)[0]["status"] == "BARE"
    assert center.commits(bare, "", 0)[0]["hash"] == head


@requires_isolation
def test_config_and_secret_paths_stay_quarantined(repo):
    initial(repo)
    trigger = repo / "unexpected"
    (repo / "plain.txt").write_text("modified\n")
    (repo / ".env").write_text("HARDCODED_FIXTURE_ONLY\n")
    git(repo, "add", ".env")
    (repo / ".gitattributes").write_text("plain.txt filter=fixture diff=fixture\n")
    git(repo, "config", "filter.fixture.clean", f"touch {trigger}")
    git(repo, "config", "diff.fixture.command", f"touch {trigger}")
    git(repo, "config", "core.fsmonitor", f"touch {trigger}")
    git(repo, "config", "include.path", "nonexistent-fixture")
    runner = monitor(repo)
    status, files = center.read_status(runner)
    assert status["modified"] and status["staged"]
    assert "[redacted]" in [item["path"] for item in files]
    assert "HARDCODED_FIXTURE_ONLY" not in center.diff(runner, "staged", "", 0)["text"]
    assert "+modified" in center.diff(runner, "", "", 0)["text"]
    (repo / "plain.txt").write_text("password=fixture-local-secret\n")
    assert center.diff(runner, "", "", 0)["status"] == "REDACTED"
    assert not trigger.exists()


@requires_isolation
def test_conflicts_and_rebase_marker(repo):
    initial(repo)
    git(repo, "checkout", "-qb", "side")
    (repo / "plain.txt").write_text("side\n")
    git(repo, "commit", "-qam", "side")
    git(repo, "checkout", "-q", "main")
    (repo / "plain.txt").write_text("main\n")
    git(repo, "commit", "-qam", "main")
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "merge", "side")
    status, files = center.read_status(monitor(repo))
    assert status["status"] == "CONFLICT" and status["conflicts"] == 1
    assert "MERGE" in status["operations"] and files[0]["kind"] == "conflict"
    (repo / ".git/rebase-merge").mkdir()
    assert "REBASE" in center.state_in_progress(repo / ".git")


@requires_isolation
def test_lfs_and_submodule(repo):
    initial(repo)
    source = repo.parent / "local-dependency"
    source.mkdir()
    git(source, "init", "-q")
    head = initial(source)
    git(
        repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(source),
        "nested",
    )
    (repo / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
    (repo / "model.bin").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:"
        + "a" * 64
        + "\nsize 12\n"
    )
    git(repo, "add", ".gitattributes", "model.bin")
    runner = monitor(repo)
    assert center.submodules(runner, repo) == [
        {"path": "nested", "expected": head, "head": head, "status": "CURRENT"},
    ]
    assert center.lfs_status(runner)["missing"] == 1


@requires_isolation
def test_catalog_http_events_and_restart(tmp_path):
    import asyncio

    import httpx
    from fastapi import FastAPI

    from worker.center import Access
    from worker.engine import Engine

    from .test_system import fixture

    async def sequence():
        engine = fixture(tmp_path)
        engine.register(engine.cwd, "demo")
        nested = engine.cwd / "extra"
        nested.mkdir()
        git(nested, "init", "-q")
        initial(nested)

        app = FastAPI()
        access = Access()
        center.mount(app, engine, access, lambda: None)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://monitor.invalid",
        ) as client:
            assert (await client.get("/api/git")).status_code == 401
            key = access.new()
            access.pair({"code": access.sessions[key]["code"], "role": "read"})
            client.cookies.set("pc_session", key)
            listing = (
                await client.get("/api/git", params={"project_id": "demo"})
            ).json()
            assert len(listing["repositories"]) == 2
            base = next(
                repo for repo in listing["repositories"] if repo["name"] == "repo"
            )
            history = (
                await client.get(
                    "/api/git/" + base["repository_id"], params={"action": "history"}
                )
            ).json()
            assert history["commits"][0]["hash"] == base["head"]
            assert (
                await client.post("/api/git/" + base["repository_id"])
            ).status_code == 405
            assert (
                await client.get(
                    "/api/git/" + base["repository_id"],
                    params={"project_id": "foreign"},
                )
            ).status_code == 409
            (engine.cwd / "app.py").write_text("different\n")
            restarted = Engine(engine.cfg, engine.cwd)
            results = await center.query(
                restarted, "demo", "status", base["repository_id"]
            )
            assert results["repository"]["modified"] == 1
            assert any(
                event["event_type"] == "REPOSITORY_STATUS_CHANGED"
                for event in restarted.events(limit=50)
            )
            listing_again = await center.query(restarted, "demo", "list")
            assert (
                listing_again["repositories"]
                == (await center.query(restarted, "demo", "list"))["repositories"]
            )
            assert (
                await center.query(restarted, "demo", "fetch", base["repository_id"])
            )["status"] == "UNSUPPORTED"

    asyncio.run(sequence())


@requires_isolation
def test_alternate_objects_are_inaccessible(repo, tmp_path):
    initial(repo)
    outside = tmp_path / "outside"
    outside.mkdir()
    git(outside, "init", "-q")
    head = initial(outside)
    (outside / "other.txt").write_text("only external test repository\n")
    git(outside, "add", ".")
    git(outside, "commit", "-qm", "external fixture")
    assert head != git(outside, "rev-parse", "HEAD").decode().strip()
    git(repo, "clone", "-q", "--shared", str(outside), "with-alternates")
    runner = monitor(repo / "with-alternates")
    with pytest.raises(git_safe.GitError):
        center.commits(runner, "", 0)


@requires_isolation
@pytest.mark.parametrize(
    "flag, length", [("--object-format=sha256", 64), ("--ref-format=reftable", 40)]
)
def test_repository_formats(repo, flag, length):
    extended = repo / "extended"
    extended.mkdir()
    git(extended, "init", "-q", "-b", "main", flag)
    head = initial(extended)
    assert len(head) == length
    assert center.read_status(monitor(extended))[0]["head"] == head


def test_planned_overlap_is_not_a_confirmed_conflict():
    tasks = [
        {
            "task_id": "a",
            "status": "RUNNING",
            "paths": ["src"],
            "changed": ["src/one.py"],
        },
        {
            "task_id": "b",
            "status": "QUEUED",
            "paths": ["src/two.py", "src-old"],
            "changed": [],
        },
        {
            "task_id": "c",
            "status": "APPLIED",
            "paths": ["src"],
            "changed": ["src/one.py"],
        },
    ]
    assert center.overlap_reports(tasks) == []
    assert center.overlap_reports(tasks, planned=True) == [
        {"first_task": "a", "second_task": "b", "paths": ["src/two.py"]},
    ]

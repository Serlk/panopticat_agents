"""Small context indexes. Read only validated local skills and tracked documents."""

import hashlib
import os
import re
import stat
import tomllib

from . import profiles as pf
from . import skill_graph, toolset, trees
from .events import public
from .policy import ROOT, SENSITIVE_PATTERN, require


def _document(e, p, scope, name):
    require(
        re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,62}", name)
        and name not in p.skill_policy.forbidden
        and name not in pf.GLOBAL
        and not name.startswith("kimi-"),
        "reserved skill",
    )
    local = e.root / "profile-skills"
    possible = [
        local / "projects" / p.project_id / scope / name,
        local / "types" / p.project_type / scope / name,
    ]
    if scope == "kimi":
        possible.append(ROOT / "skills/kimi" / name)
    present = [d / "SKILL.md" for d in possible if (d / "SKILL.md").exists()]
    # A common document is invisible until the operator explicitly pins
    # its exact version under this project's own private scope.
    ref = possible[0] / "COMMON.sha256"
    if ref.exists() or ref.is_symlink():
        require(
            not present and name in getattr(p.skills, scope), "ambiguous common skill"
        )
        pin = _read_regular(ref).strip()
        require(re.fullmatch(rb"[0-9a-f]{64}", pin), "invalid common skill pin")
        f = local / "common" / scope / name / "SKILL.md"
        body = _read_regular(f)
        require(
            hashlib.sha256(body).hexdigest().encode() == pin, "common skill changed"
        )
    else:
        require(len(present) == 1, "unknown or ambiguous skill")
        f = present[0]
        body = _read_regular(f)
    return f, body, skill_description(body, scope, name)


def _read_regular(f):
    require(f.resolve() == f and f.is_file(), "unsafe skill")
    # Check and read the same regular file. Never follow a replaced path component.
    parent = os.open(f.anchor, os.O_DIRECTORY | os.O_RDONLY)
    try:
        for directory in f.parts[1:-1]:
            child = os.open(
                directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent
            )
            os.close(parent)
            parent = child
        fd = os.open(f.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_size <= 16384
            and info.st_uid in {0, os.getuid()}
            and not info.st_mode & 0o022,
            "unsafe skill",
        )
        body = stream.read(16385)
        require(
            len(body) == info.st_size and os.fstat(fd).st_ctime_ns == info.st_ctime_ns,
            "skill changed",
        )
    return body


def skill_description(body, scope, name):
    require(not SENSITIVE_PATTERN.search(body), "unsafe skill")
    text = body.decode()
    match = re.match(r"^---\nname: ([\w.+-]+)\ndescription: ([^\n]+)\n---\n", text)
    require(
        match and match[1] == name and text[match.end() :].strip(), "invalid SKILL.md"
    )
    if scope != "codex":
        require(
            not re.search(
                r"(?i)kimi[_-](?:worker|task|approve|apply|parallel|feedback|orchestrator)|spawn_agent|mcp__codex",
                text,
            ),
            "recursive skill",
        )
    return match[2]


def catalog_path(e, p, scope, name):
    return _document(e, p, scope, name)[0]


def catalog(e, p):
    tpl = pf.templates()[p.project_type]
    core = {pf.SKILLS[k] for k in tpl.categories if k in pf.SKILLS} | {
        "task-report",
        "review-feedback",
    }
    core.update(tpl.skills)
    enabled = {
        "codex": list(p.skills.codex),
        "shared": list(p.skills.shared),
        "kimi": sorted(core | set(p.skills.kimi)),
    }
    scopes = {}
    for scope, group in enabled.items():
        for name in group:
            require(
                name not in scopes
                and name not in pf.GLOBAL
                and not name.startswith("kimi-"),
                "conflicting skill name",
            )
            scopes[name] = scope
    skill_graph.validate(p.skill_policy, scopes)
    entries = {}
    for name, scope in scopes.items():
        if name not in p.skill_policy.forbidden:
            path, raw, description = _document(e, p, scope, name)
            base = e.root / "profile-skills"
            origin = (
                "common"
                if path.is_relative_to(base / "common")
                else "project"
                if path.is_relative_to(base / "projects")
                else "type"
                if path.is_relative_to(base / "types")
                else "builtin"
            )
            entries[name] = skill_graph.Entry(
                scope, hashlib.sha256(raw).hexdigest(), len(raw), description, origin
            )
    return skill_graph.Catalog(p.skill_policy, entries, scopes)


def skill_catalog(e, p):
    return catalog(e, p).names()


def selected(e, p, category, extra=(), agent="kimi"):
    group, _ = scoped_bundle(e, p, catalog(e, p), category, extra, agent)
    return group.hashes


def scoped_bundle(e, p, index, category, extra, agent, *, revision=None):
    """Apply a release only to an already selected, otherwise permitted bundle."""
    from . import skill_release

    base = index.bundle(category, extra, agent)
    if base.blocked or base.missing or not base.hashes:
        return base, None
    active = skill_release.resolve(e, p, category, agent, index, revision=revision)
    if not active or active.name not in base.hashes:
        return base, None
    group = active.apply(index).bundle(category, extra, agent)
    if group.blocked or group.missing or group.hashes.keys() != base.hashes.keys():
        # A longer optional description must never displace required instructions.
        return base, None
    return group, active


def selection(profile, agent):
    # Old jobs only froze the Kimi set. Never infer a Codex grant from it.
    if agent == "kimi":
        return profile.get("selected", {})
    if agent == "codex":
        return profile.get("codex_selected", {})
    return {}


def prerequisites(p, hashes):
    return {dep for name in hashes for dep in p.skill_policy.requires.get(name, ())}


def required_reads(profile, agent):
    return set(profile["required_skills"]).union(
        profile.get("skill_reads", {}).get(agent, ())
    )


def matches_selection(e, p, profile, agent, *, checked_revision=None):
    """Only this provider's frozen selection is relevant to admission."""
    if agent not in ("codex", "kimi"):
        return not profile.get("required_skills")
    if agent in profile.get("skill_blocks", {}):
        return False
    expected = selection(profile, agent)
    required = set(profile.get("required_skills", ()))
    if not required <= expected.keys():
        return False
    if not expected and not p.skill_policy.model_fields_set:
        return True
    # A previously optional file becoming mandatory needs a new inspection
    # contract, even if its digest is already in this provider's frozen set.
    if not set(skill_graph.closure(p.skill_policy, required)) <= required:
        return False
    if not set(skill_graph.closure(p.skill_policy, expected)) <= expected.keys():
        return False
    index = catalog(e, p)
    if pin := profile.get("skill_versions", {}).get(agent):
        from . import atlas, skill_release

        try:
            active = skill_release.resolve(
                e,
                p,
                profile["category"],
                agent,
                index,
                pin=pin,
                revision=checked_revision,
            )
            require(active.name in expected, "version not selected")
            index = active.apply(index)
        except atlas.ERRORS:
            return False
    current = index.bundle(profile["category"], required, agent)
    return (
        not current.blocked
        and not current.missing
        and current.hashes == expected
        and prerequisites(p, expected) <= required_reads(profile, agent)
    )


def _verified(e, p, hashes, agent):
    for name, digest in hashes.items():
        require(agent in ("codex", "kimi"), "unsupported skill provider")
        path, raw, _ = _document(
            e, p, "shared" if name in p.skills.shared else agent, name
        )
        require(hashlib.sha256(raw).hexdigest() == digest, "skill changed")
        yield name, path, raw


def skill_files(e, p, hashes, agent="kimi"):
    return {name: path for name, path, _ in _verified(e, p, hashes, agent)}


def verified_text(e, p, hashes, agent, *, category=None, pin=None):
    """A pinned description may replace only the matched, verified instruction."""
    order = tuple(hashes)
    active = None
    if pin:
        from . import skill_release

        active = skill_release.resolve(e, p, category, agent, catalog(e, p), pin=pin)
        require(hashes.get(active.name) == active.entry.digest, "wrong skill version")
        hashes = {name: d for name, d in hashes.items() if name != active.name}
    result = {name: raw.decode() for name, _, raw in _verified(e, p, hashes, agent)}
    if active:
        result[active.name] = active.content.decode()
        return {k: result[k] for k in order}
    return result


def frozen_text(e, p, profile, agent):
    return verified_text(
        e,
        p,
        selection(profile, agent),
        agent,
        category=profile.get("category"),
        pin=profile.get("skill_versions", {}).get(agent),
    )


def tools(names):
    ready = [name for name in names if toolset.command(name)]
    return {"available": sorted(set(ready)), "missing": sorted(set(names) - set(ready))}


def inventory(e, pid):
    project = e.project(pid)
    from . import cloud, git_safe

    git = git_safe.Git(cloud.layout(project))
    revision = git.git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    entries = {}
    for line in git.git("ls-tree", "-rlz", revision).split(b"\0"):
        if not line:
            continue
        meta, raw = line.split(b"\t", 1)
        mode, kind, oid, size = meta.decode().split()
        if mode not in {"100644", "100755"} or kind != "blob":
            continue
        try:
            name = raw.decode()
            trees.pathcheck(name, project.exclude)
        except ValueError:
            continue
        if len(entries) >= 10000:
            break
        entries[name] = (oid, int(size))
    return git, revision, entries


def content(git, entry):
    oid, size = entry
    require(size <= 131072, "document too large")
    body = git.git("cat-file", "blob", oid)
    require(len(body) == size and not SENSITIVE_PATTERN.search(body), "unsafe document")
    return body.decode()


def knowledge(e, p, query="", validate=False):
    git, revision, entries = inventory(e, p.project_id)
    docs = list(
        dict.fromkeys(
            [
                *p.knowledge,
                *sorted(
                    k
                    for k in entries
                    if k.lower().endswith((".md", ".rst")) and len(k) < 160
                ),
            ]
        )
    )[:64]
    missing = [k for k in p.knowledge if k not in entries]
    hits = []
    partial = []
    folded = query.casefold()
    anchor = re.compile(r"(?<!\w)" + re.escape(folded) + r"(?!\w)") if query else None
    invalid = []
    for k in docs if query or validate else []:
        if k not in entries:
            continue
        try:
            text = content(git, entries[k])
            if not text.strip():
                invalid.append(k)
            if query:
                for n, line in enumerate(text.splitlines(), 1):
                    body = line.casefold()
                    if folded not in body:
                        continue
                    full = anchor.search(body)
                    target = hits if full else partial
                    if len(target) < 8:
                        target.append(
                            {
                                "path": public(k),
                                "line": n,
                                "excerpt": public(line)[:180],
                                "match": "whole" if full else "substring",
                                "verified_document": k in p.knowledge
                                and revision == p.verified_revision,
                            }
                        )
                    if len(hits) >= 8:
                        break
        except (ValueError, OSError):
            invalid.append(k)
        if len(hits) >= 8:
            break
    return {
        "documents": [public(k) for k in docs if k in entries],
        "missing": missing,
        "invalid": invalid,
        "revision": revision,
        "verified_revision": p.verified_revision,
        "stale": revision != p.verified_revision,
        "untrusted_matches": hits or partial,
    }


def generate(e, pid):
    git, revision, entries = inventory(e, pid)

    def has(suffix):
        return any(k.endswith(suffix) for k in entries)

    languages = {
        ".c": "C",
        ".cpp": "C++",
        ".cs": "CSharp",
        ".py": "Python",
        ".go": "Go",
        ".rs": "Rust",
        ".ts": "TypeScript",
        ".tsx": "TSX",
        ".js": "JavaScript",
        ".ps1": "PowerShell",
        ".sh": "Bash",
        ".tf": "Terraform",
        ".gd": "GDScript",
        ".java": "Java",
        ".kt": "Kotlin",
    }
    stack = sorted({v for ext, v in languages.items() if has(ext)})
    markers = [
        "CMakeLists.txt",
        "Cargo.toml",
        "package.json",
        "pyproject.toml",
        "go.mod",
        "Makefile",
        "AGENTS.md",
        "README.md",
        "project.godot",
        "platformio.ini",
        "ProjectSettings/ProjectVersion.txt",
        "AndroidManifest.xml",
        "Dockerfile",
        "pytest.ini",
        "vite.config.ts",
        "SKILL.md",
    ]
    evidence = [x for x in markers if has(x)]
    if any("test" in k.lower() for k in entries):
        evidence.append("test paths")
    choices = [
        kind
        for path, kind in [
            ("project.godot", "godot_game"),
            (".uproject", "unreal_game"),
            ("ProjectSettings/ProjectVersion.txt", "unity_game"),
            ("platformio.ini", "embedded"),
            (".tf", "infrastructure"),
            ("vite.config.ts", "web_application"),
            ("AndroidManifest.xml", "mobile_application"),
        ]
        if has(path)
    ]
    assumptions = []
    if ".panopticat.toml" in entries:
        try:
            proposed = tomllib.loads(content(git, entries[".panopticat.toml"]))
            hint = proposed.get("project_type")
            if hint in pf.templates():
                assumptions.append("Untrusted manifest type hint: " + hint)
        except (ValueError, TypeError):
            assumptions.append("Invalid manifest ignored")
    version, old = pf.stored(e, pid)
    p = old.model_copy(deep=True)
    if not version:
        p.project_type = choices[0] if len(choices) == 1 else "generic"
        if len(choices) != 1:
            assumptions.append("Project type requires confirmation")
    p.technology_stack = sorted(set(stack + p.technology_stack))
    p.knowledge = list(
        dict.fromkeys(
            [
                *p.knowledge,
                *[
                    k
                    for k in entries
                    if k
                    in (
                        "README.md",
                        "ARCHITECTURE.md",
                        "TESTING_GUIDE.md",
                        "SECURITY.md",
                        "AGENTS.md",
                    )
                ],
            ]
        )
    )[:32]
    return pf.dump(p), {
        "evidence": evidence + stack + ["HEAD " + revision[:10]],
        "assumptions": assumptions,
    }

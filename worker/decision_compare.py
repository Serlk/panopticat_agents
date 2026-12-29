"""One operator-selected decision at two verified profile publications."""

from . import (
    decision_evidence,
    decision_history,
    git_center,
    lab_artifacts,
    lab_release,
    lab_replay,
    monitor_history,
    trees,
)
from . import experience as ex
from .policy import require


def position(e, pid, binding, token):
    require(token.get("decision"), "decision reference required")
    state = ex.request(e, pid, token["before"], 1, token)
    profile = state["profile"]
    git = state["git"]
    require(profile and profile.verified_revision and git, "no source")
    repository = git_center.identify(git.repo.common)
    require(
        token["scope"] == lab_replay.reading_scope(pid, binding, state, repository),
        "scope changed",
    )
    path_id, version, rev, oid = token["decision"]
    require(
        state["version"] == version and profile.verified_revision == rev,
        "publication changed",
    )
    path = next((p for p in profile.knowledge if trees.digest(p) == path_id), None)
    require(
        path
        and path in state["current_paths"]
        and decision_history.candidate(path)
        and ex.allowed_path(path, state["root"], state["project"], pid),
        "path unavailable",
    )
    return state, path, oid


def preceding(e, pid, point):
    state, path, _ = point
    token = state["replay"]
    publication = ex.profile_publication(e, pid, state["cutoff"], token)
    # Strictly before this publication, even for equal wall-clock timestamps.
    cut = {**token, "before": publication[0], "tie_limit": publication[3] - 1}
    v, profile, _ = ex.profile_at(e, pid, cut["before"], cut)
    require(
        profile and profile.verified_revision and v + 1 == state["version"],
        "no previous publication",
    )
    cut["decision"] = [trees.digest(path), v, profile.verified_revision, None]
    return cut


async def read(e, pid, target, baseline=None):
    readers = getattr(e, "experience_readers", 0)
    require(readers < 2 and not e.db.in_transaction, "history busy")
    e.assert_current()
    binding = lab_artifacts.history_binding(e, pid)
    current = position(e, pid, binding, lab_replay.resume(target, None))
    other = position(
        e,
        pid,
        binding,
        lab_replay.resume(baseline, None)
        if baseline is not None
        else preceding(e, pid, current),
    )
    require(
        current[1] == other[1] and current[0]["version"] != other[0]["version"],
        "different publications required",
    )
    points = sorted((current, other), key=lambda p: p[0]["version"])

    def check():
        require(
            not e.db.in_transaction
            and lab_artifacts.history_binding(e, pid) == binding,
            "registration changed",
        )
        for state, path, _ in points:
            ex.require_current(e, pid, state)

    check()
    e.experience_readers = readers + 1
    try:
        refs = [(state["profile"].verified_revision, oid) for state, _, oid in points]
        data = await monitor_history.offload(
            decision_history.compare_git, current[0]["git"], current[1], refs
        )
        check()
        # No WAL snapshot spans a Git read. Only follow a possible integration
        # and resolve its current task and proof together after the await.
        commits = {
            state["profile"].verified_revision
            for state, _, _ in points
            if decision_evidence.candidate(e, pid, state)
        }
        parents = {}
        if commits:
            parents = await monitor_history.offload(
                decision_evidence.changed_parents,
                current[0]["git"],
                current[1],
                commits,
            )
            check()
        sides = list(zip(("before", "after"), points, strict=True))
        for side, (state, _, _) in sides:
            data[side] = {
                "version": state["version"],
                "revision": state["profile"].verified_revision,
            }
        if parents:
            with lab_release.snapshot(e):
                for side, (state, path, _) in sides:
                    rev = data[side]["revision"]
                    if rev in parents:
                        evidence = decision_evidence.link(
                            e, pid, state, path, parents[rev]
                        )
                        if evidence:
                            data[side]["evidence"] = evidence
            check()
        return data
    finally:
        e.experience_readers -= 1


async def renamed_check(e, pid, event_id, ref, offset):
    """Resolve just one independent test under the current project's grants."""
    from . import task_outputs

    readers = getattr(e, "experience_readers", 0)
    require(readers < 2 and not e.db.in_transaction, "history busy")
    e.assert_current()
    token = lab_replay.resume(ref.removeprefix("adr1."), None)
    require(token.get("event") == event_id and token.get("rename"), "wrong event")
    binding = lab_artifacts.history_binding(e, pid)
    state, path, _ = position(e, pid, binding, token["position"])
    commit = state["profile"].verified_revision
    e.experience_readers = readers + 1
    try:
        parents = await monitor_history.offload(
            decision_evidence.changed_parents, state["git"], path, {commit}
        )
        require(commit in parents, "missing document change")

        def verify():
            with lab_release.snapshot(e):
                ex.require_current(e, pid, state)
                require(
                    lab_artifacts.history_binding(e, pid) == binding, "scope changed"
                )
                result = decision_evidence.evidence(
                    e, pid, state, path, parents[commit]
                )
                require(result, "no evidence")
                proof, task, rename = result
                require(
                    token["rename"] == rename
                    and proof["output"]["event"] == event_id
                    and token["proof"] == trees.digest(proof),
                    "evidence changed",
                )
                return task, proof["output"]

        # No read transaction spans the blob read. Recheck even if retention
        # expired, the file went missing, or local integrity validation failed.
        task, link = verify()
        page = task_outputs._read_page(
            e, task["task_id"], task, -1, link["number"], offset, 8000, link["ref"]
        )
        require((task, link) == verify(), "task changed")
        return {**page, "ref": ref}
    finally:
        e.experience_readers -= 1

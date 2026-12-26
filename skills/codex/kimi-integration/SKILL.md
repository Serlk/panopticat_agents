---
name: kimi-integration
description: Integrate reviewed local changes with the kimi-worker gate.
---

Verify approval, independent test and result hashes agree. Check current branch and user changes. Respect project and Codex permissions. For SAFE obtain interactive confirmation via the local admin command. Use kimi_apply only with the approved digest. Stop on dirty checkout, conflicts, changed HEAD or failed verification. Never stash or reset. Record commit and rollback instructions. Never push or deploy.

Use git_repository for scoped local status only where permitted. Never impersonate a human reviewer. Recheck the target branch, base and reviewed test revision after any handoff.

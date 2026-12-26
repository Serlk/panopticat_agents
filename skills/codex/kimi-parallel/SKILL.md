---
name: kimi-parallel
description: Schedule independent work and collect parallel results through kimi-worker.
---

Declare disjoint relative paths and existing depends_on IDs. In primary chats queue one nonblocking project_delegate per independent task using the same current chat_ref and distinct scopes. Use kimi_parallel only for legacy batches of up to eight jobs that can read the entire approved snapshot. Keep Codex edits separate. While they run, implement independent pieces or review completed work. Use kimi_collect at natural milestones. Use kimi_wait only when blocked, never tight poll loops. Recheck base after every integration. Reconcile stale results through a fresh reviewed task.

Check agent_providers for actual ownership and shared pools before allocating parallel work. Never issue the same job twice.

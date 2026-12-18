---
name: plan-tasks
description: Turn an approved spec into atomic tasks in docs/TASKS.md with files and verify commands. Use after a spec in specs/ is approved.
---

# Plan Tasks

Append tasks to `docs/TASKS.md` on main, one line each:

`- [ ] T<n>: <atomic task> | files: <every file it touches> | verify: \`<exact command>\` -> <expected result>`

- First have the architect grill the plan against the code; decisions go in docs/DECISIONS.md, terms in docs/GLOSSARY.md.
- Each task fits one focused change. Skeleton and test harness come first.
- A task without a pass/fail verify command is not a task; rewrite it.
- Mark tasks with disjoint `files:` lists as parallel-safe; tasks sharing any file run in sequence.
- Run `bash scripts/check.sh` to confirm every task has `files:` and `verify:`.
- Show the plan in 2-3 bullets and wait for approval before any implementation.

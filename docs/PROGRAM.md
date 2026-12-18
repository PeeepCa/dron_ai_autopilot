# Program

The loop an agent runs unattended. On anything ambiguous, stop and ask.

You are the orchestrator: hand each step to its agent in `.claude/agents/`. Before the loop, new input goes through the triage skill; open questions go to the researcher, then the spec-writer skill writes the spec and the architect (plan-tasks skill) fills docs/TASKS.md.

1. On a clean main, read docs/ARCHITECTURE.md and docs/TASKS.md. Pick the first unticked task whose `files:` overlap no task in flight.
2. State the plan (2-3 bullets, files affected) and your assumptions. Unattended: put them in the commit message.
3. `bash scripts/wt-new.sh T<n>`. The tester commits the failing test, if the task needs one. As the implementer, work only inside `../wt/T<n>`; commit when the task's verify command passes. The qa agent then uses the app through CLAUDE.md's `Run:` command; failures go back to the implementer. The documenter then updates the docs in `files:`.
4. As the reviewer, read `git diff main...task/T<n>`. On reject, fix and re-review, at most 3 rounds; then `bash scripts/wt-drop.sh T<n>` and stop the loop.
5. `bash scripts/wt-done.sh T<n>` runs verify, merges and removes the worktree. If verify fails, fix it in the worktree or drop it.
6. On main, tick the task in docs/TASKS.md and commit. Repeat from 1.

Every wt-done and wt-drop appends `epoch<TAB>id<TAB>pass|fail|drop` to `attempts.tsv` (gitignored). Read it before retrying a task.

Proposed task lines from qa or the reviewer, and failures that are not this task's, become new tasks on main through triage.

Models: implementer, tester, documenter and qa run on sonnet (`model:` in their files). Architect, researcher, reviewer and deployer are pinned to `model: opus`, because the plan sets the cost of everything after it and a weak review or deploy is the costliest mistake.

A deploy task goes to the deployer, on main, only after a human go-ahead.

Stop when no unticked task remains, or after 3 drops in a row, and report `attempts.tsv`.

Never edit verify commands or their tests unless the task says so.

## Running in a Claude project thread

- Start each role with the Agent tool, `subagent_type` set to the agent's name. Give it the task id, the worktree path and the task line.
- Agents cannot start agents; you start every one of them.
- Run the loop on a local main. Push only to the thread's branch (`git push -u origin main:<thread branch>`), never to origin main, then open one PR for the batch. The PR merge is the human gate.
- Post the plan before the loop and the PR link after it.

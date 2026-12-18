---
name: bugfix-repro
description: Fix a bug by reproducing it with a failing test first. Use for any bug report; never guess a fix.
---

# Bugfix With Reproduction

1. Write or run a test that fails because of the bug. Show the failing output.
2. If you cannot make it fail, stop and report what you tried. Do not fix.
3. Apply the smallest surgical edit to the target function only.
4. Re-run the test and show it passing, then run the task's full verify command.

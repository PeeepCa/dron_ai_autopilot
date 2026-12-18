#!/usr/bin/env bash
set -eu
id=${1:?usage: wt-new.sh T<n>}
cd "$(git rev-parse --show-toplevel)"
[ "$(git branch --show-current)" = main ] || { echo "not on main" >&2; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "main is dirty" >&2; exit 1; }
git worktree add "../wt/$id" -b "task/$id"

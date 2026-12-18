#!/usr/bin/env bash
set -eu
id=${1:?usage: wt-drop.sh T<n>}
cd "$(git rev-parse --show-toplevel)"
git worktree remove --force "../wt/$id"
git branch -D "task/$id"
printf '%s\t%s\tdrop\n' "$(date +%s)" "$id" >> attempts.tsv

#!/usr/bin/env bash
set -eu
SRC=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?usage: test-wt.sh new|done}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
git init -q -b main "$tmp/repo"
cd "$tmp/repo"
mkdir docs
cp "$SRC/.gitignore" .
printf -- '- [ ] T1: x | files: done.txt | verify: `test -f done.txt` -> exit 0\n' > docs/TASKS.md
git add -A
git commit -q -m init
fail() { echo "FAIL: $*"; exit 1; }
case $mode in
new)
  bash "$SRC/scripts/wt-new.sh" T1
  [ -d "$tmp/wt/T1" ] || fail "no worktree"
  [ "$(git -C "$tmp/wt/T1" branch --show-current)" = task/T1 ] || fail "wrong branch"
  echo dirty > junk
  bash "$SRC/scripts/wt-new.sh" T2 2>/dev/null && fail "dirty main accepted"
  ;;
done)
  bash "$SRC/scripts/wt-new.sh" T1
  bash "$SRC/scripts/wt-done.sh" T1 2>/dev/null && fail "merged on failing verify"
  [ -d "$tmp/wt/T1" ] || fail "worktree removed on failure"
  touch "$tmp/wt/T1/done.txt"
  git -C "$tmp/wt/T1" add -A
  git -C "$tmp/wt/T1" commit -q -m T1
  bash "$SRC/scripts/wt-done.sh" T1
  [ -f done.txt ] || fail "not merged"
  [ ! -d "$tmp/wt/T1" ] || fail "worktree kept"
  git rev-parse --verify -q task/T1 >/dev/null && fail "branch kept"
  ;;
drop)
  bash "$SRC/scripts/wt-new.sh" T1
  git -C "$tmp/wt/T1" commit -q --allow-empty -m wip
  touch "$tmp/wt/T1/uncommitted"
  bash "$SRC/scripts/wt-drop.sh" T1
  [ ! -d "$tmp/wt/T1" ] || fail "worktree kept"
  git rev-parse --verify -q task/T1 >/dev/null && fail "branch kept"
  ;;
log)
  bash "$SRC/scripts/wt-new.sh" T1
  bash "$SRC/scripts/wt-done.sh" T1 2>/dev/null && fail "merged on failing verify"
  grep -q "$(printf '\tT1\tfail')" attempts.tsv || fail "no fail line"
  touch "$tmp/wt/T1/done.txt"
  git -C "$tmp/wt/T1" add -A
  git -C "$tmp/wt/T1" commit -q -m T1
  bash "$SRC/scripts/wt-done.sh" T1
  grep -q "$(printf '\tT1\tpass')" attempts.tsv || fail "no pass line"
  bash "$SRC/scripts/wt-new.sh" T2
  bash "$SRC/scripts/wt-drop.sh" T2
  grep -q "$(printf '\tT2\tdrop')" attempts.tsv || fail "no drop line"
  ;;
*) fail "unknown mode $mode" ;;
esac
echo PASS

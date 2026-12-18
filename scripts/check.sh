#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
words=$(wc -w < docs/ARCHITECTURE.md)
[ "$words" -lt 250 ] || { echo "ARCHITECTURE.md has $words words (limit 249)" >&2; exit 1; }
bad=$(grep -E '^- \[' docs/TASKS.md | grep -vE 'files:.*verify:' || true)
[ -z "$bad" ] || { echo "tasks missing files: or verify:" >&2; echo "$bad" >&2; exit 1; }
